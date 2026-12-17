# Conventions of quimerajax

Each statement below is what `src/quimerajax` implements and what the named test in `tests/` checks. Tests are written
`file::function`. $`\hbar = 1`$. Statements decided but not yet implemented are listed separately at the end, without
tests, and move up when their phase is done.

## Configuration

Quimera reads `QUIMERAJAX_PRECISION` and `QUIMERAJAX_DEVICE` or accepts explicit Python setters.
Both choices are required before a physics import. Double precision enables JAX x64, with complex128
states and float64 real quantities. JAX backend and x64 settings apply to the Python process.
See `tests/test_configuration.py` and `tests/test_standalone.py`.

## States and operators are complex

States and operators are arrays of the configured complex dtype, also when every imaginary part vanishes; real arrays,
lists, scalars and the other precision are refused with TypeError, nothing is converted.
Tests: `test_type_checks.py::test_non_complex_inputs_are_refused`,
`test_type_checks.py::test_complex_array_of_the_other_precision_is_refused`.

## Qudit dimensions and mode cutoffs

A qudit has dimension $`d \ge 2`$. A mode has a cutoff $`n_{\max} \ge 0`$, the largest occupation kept, and so
$`n_{\max} + 1`$ Fock levels. Both are integers (Python or NumPy); floats such as 3.0, booleans and strings are
refused with ValueError instead of being truncated.
Tests: `test_type_checks.py::test_cutoff_accepts_integers_from_zero`,
`test_type_checks.py::test_negative_cutoff_is_refused`,
`test_type_checks.py::test_qudit_dimension_below_two_is_refused`,
`test_type_checks.py::test_non_integers_are_refused_not_truncated`.

## Site types and registers

A register is a tuple of typed sites, `qudit(d, name)` or `boson(n_max, name)`, with unique names. Site 0 is the most
significant index of the flattened state, as in the whole family. Cutoff-0 bosons are left out of the engine register
(only active axes participate in contractions); their axes of length 1 are a free reshape.
Tests: `test_registers.py::test_sites_and_local_dimensions`,
`test_registers.py::test_engine_register_drops_cutoff_zero_bosons`,
`test_hybrid_register.py::test_every_representation_equals_the_independent_reference` (numpy kron, site 0 first).

## Fock basis and boson operators

Index $`n`$ of a boson site is the occupation $`n`$, ascending; $`\hat a|n\rangle = \sqrt n|n-1\rangle`$,
$`\hat x = (\hat a + \hat a^\dagger)/\sqrt 2`$, $`\hat p = -i(\hat a - \hat a^\dagger)/\sqrt 2`$ (QuTiP). Products on
one site are multiplied as truncated matrices in the written order, without normal ordering. Displacement and squeezing
are exponentials of the truncated generators, $`D(\alpha) = e^{\alpha\hat a^\dagger - \alpha^*\hat a}`$,
$`S(z) = e^{(z^*\hat a^2 - z\hat a^{\dagger 2})/2}`$, as `qutip.displace` and `qutip.squeeze`. This differs from a qudit
in the descending magnetic basis, where index 0 is $`m = +F`$.
Tests: `test_boson_operators.py::test_single_mode_operators_equal_qutip`,
`test_boson_operators.py::test_defining_relations`,
`test_boson_operators.py::test_products_of_labels_are_multiplied_in_the_written_order`,
`test_boson_operators.py::test_displacement_and_squeezing_equal_qutip`.

## Typed factors

A boson label on a qudit site, or a qudit label (`Fx`, `Fy`, `Fz`, `F+`, `F-`) on a boson site, is a TypeError. Qudit
labels are local angular-momentum matrices; for a qubit $`F_\pm = \sigma_\pm`$ and $`F_a = \sigma_a/2`$.
Tests: `test_hybrid_register.py::test_invalid_terms_are_refused`,
`test_hybrid_register.py::test_jaynes_cummings_register_equals_qutip`.

## Scalars keep the precision

Coefficients and amplitudes (couplings, $`\alpha`$, $`z`$) are Python numbers or 0-d arrays of the configured real or
complex dtype. Real-valued parameters such as durations, thermal occupations, and real couplings require a real
scalar. A NumPy scalar or array of a different floating-point precision raises TypeError. Integer couplings enter
model arithmetic in the configured real dtype.
Tests: `test_boson_operators.py::test_invalid_scalars_are_refused`,
`test_hybrid_register.py::test_coefficient_of_the_other_precision_is_refused`.

## Ground states

`ground_states.find_ground_state_with_lanczos` and `find_low_lying_states_with_lanczos` use restarted Lanczos on the
matrix-free action; the functions ending in `_with_full_matrix` diagonalise the dense matrix. A returned state is
normalised and its amplitude of largest modulus is real and positive. The residual norm
$`\|\hat H v - E v\|`$ is measured with one action of $`\hat H`$, and `converged` is true exactly when it is at
most `tolerance` times $`\max(1, |E|)`$. Low-lying states are sorted by energy, are orthonormal also inside a
degenerate level, and come with the gap $`E_1 - E_0`$ and a flag for a ground level degenerate within
`degeneracy_tolerance`. Coefficients are arguments of the compiled solver, so a batch over coefficients compiles once.
Tests: `test_ground_states.py::test_lanczos_ground_state_agrees_with_dense_diagonalisation`,
`test_ground_states.py::test_full_matrix_ground_state_agrees_with_lanczos`,
`test_ground_states.py::test_phase_convention_largest_amplitude_is_real_positive`,
`test_ground_states.py::test_agrees_with_scipy_eigsh_beyond_the_dense_path`,
`test_ground_states.py::test_low_lying_states_agree_with_dense_energies_and_level_projectors`,
`test_ground_states.py::test_degenerate_level_comes_out_as_an_orthonormal_basis_of_the_level`,
`test_ground_states.py::test_residual_and_convergence_flag_are_honest`,
`test_ground_states.py::test_batch_over_coefficients_equals_single_solves_and_compiles_once`.

The derivative of the energy of `find_ground_state_with_full_matrix` is the Hellmann-Feynman rule
$`dE = \langle\psi|d\hat H|\psi\rangle`$, attached to the solver, in forward and reverse mode and in batches; a
gradient of the energy alone forms no derivative of an eigenvector. The rule is itself differentiable (second
derivatives equal those of `jnp.linalg.eigvalsh`). The derivative of the state is that of `jnp.linalg.eigh` with the
phase convention. The dense solver builds the matrix once and fixes the phase of the returned states only.
Tests: `test_ground_states.py::test_full_matrix_energy_derivative_is_hellmann_feynman`,
`test_ground_states.py::test_full_matrix_energy_rule_agrees_in_both_modes_in_batches_and_with_finite_differences`.

The state and the energy of `find_ground_state_with_lanczos` are differentiable in the coefficients in forward and
reverse mode, also in batches, by a rule at the converged solution (Hellmann-Feynman for the energy, a
conjugate-gradient solve on the complement of the state for its response); the derivative of the state includes the
phase convention and equals that of the full-matrix solver. The diagnostics carry no derivative. The rule assumes a
converged state and a non-degenerate ground level. `get_two_shift_derivative` is the central difference
$`(f(c + \delta g) - f(c - \delta g)) / 2\delta`$.
Tests: `test_ground_states.py::test_lanczos_derivatives_agree_in_both_modes_with_the_dense_solver_and_finite_differences`,
`test_ground_states.py::test_batched_gradient_of_the_lanczos_energy_equals_single_gradients`,
`test_ground_states.py::test_diagnostics_carry_no_derivative`.

`get_local_expectation_values` returns $`\langle\psi|\hat O_a|\psi\rangle`$ or $`\mathrm{tr}(\hat\rho\,\hat O_a)`$
for one-site operators, without dividing by the norm or the trace.
All operators on one site are stacked and contracted at once with the reduced matrix of the site.
`get_stacked_local_expectation_values` returns the same values for operators on one site given as one array
$`(A, d, d)`$.
Tests: `test_ground_states.py::test_local_expectation_values_agree_with_the_dense_matrices`,
`test_ground_states.py::test_stacked_local_expectation_values_equal_the_listed_ones`,
`test_ground_states.py::test_stacked_expectation_gradients_equal_the_plain_contraction`.

## Displacement Hamiltonian

`model_builders.get_displacement_terms` returns $`\hat H(x) = \tfrac12\sum_a (\hat X_a - x_a)^2`$ as ordinary
terms, with the square expanded and the constant $`\sum_a x_a^2/2`$ as one identity term. The values $`x_a`$ enter
the coefficients and, for terms on one qudit alone, the entries of one summed matrix on that qudit; the structure
of the terms does not depend on them. The terms of the expansion that act on one qudit alone are summed into one
matrix, so one qudit with any number of matrix operators gives two terms. `get_stacked_displacement_terms` returns
these two terms, $`\tfrac12\sum_a \hat X_a^2 - \sum_a x_a \hat X_a`$ and the constant, for operators on one
qudit given as one array $`(A, d, d)`$, each sum one contraction. Operators and image values may be traced, and
changing either does not recompile a solver.
Tests: `test_model_builders.py::test_displacement_terms_equal_the_square_written_with_dense_matrices`,
`test_model_builders.py::test_displacement_ground_states_of_many_images_compile_once`,
`test_model_builders.py::test_displacement_terms_refuse_invalid_images`,
`test_model_builders.py::test_one_qudit_displacement_terms_are_summed_into_one_matrix`,
`test_model_builders.py::test_displacement_energy_gradients_in_the_operators_equal_the_plain_contraction`,
`test_model_builders.py::test_changing_the_image_or_the_operators_does_not_recompile`,
`test_model_builders.py::test_stacked_displacement_terms_refuse_invalid_arguments`.

## Thermal states

The Gibbs state is $`\hat\rho = e^{-\beta\hat H}/Z`$ with $`k_B = 1`$ and $`\beta \ge 0`$ in units of inverse
energy. Every density tensor returned by `thermal_states` is in the computational basis of the register, ket axes
first: the Boltzmann weights, diagonal in the eigenbasis, are rotated back as
$`\hat\rho = V\,\mathrm{diag}(w)\,V^\dagger`$. $`\beta = 0`$ gives the maximally mixed state and large
$`\beta`$ the equal mixture of the ground level. Weights built from a subset of levels are normalised over that
subset.
Tests: `test_thermal_states.py::test_gibbs_state_agrees_with_the_matrix_exponential_in_the_computational_basis`,
`test_thermal_states.py::test_expectation_values_need_the_rotation_to_the_computational_basis`,
`test_thermal_states.py::test_weighted_sum_over_eigenstates_equals_the_density_tensor_route`,
`test_thermal_states.py::test_limits_of_infinite_and_zero_temperature`,
`test_thermal_states.py::test_low_temperature_state_from_the_lowest_lanczos_states`,
`test_thermal_states.py::test_gibbs_weights_and_invalid_arguments`.

## Decided, implemented in later phases (no tests yet)

- A spin-S bus and a bosonic bus are compared through the Holstein-Primakoff map, which pairs $`m = S - n`$ with
  occupation $`n`$ (first application).
- No implicit rotating-wave approximation: RWA Hamiltonians are separate builders (phase 2).
