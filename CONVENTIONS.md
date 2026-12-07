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

## Decided, implemented in later phases (no tests yet)

- A spin-S bus and a bosonic bus are compared through the Holstein-Primakoff map, which pairs $`m = S - n`$ with
  occupation $`n`$ (first application).
- No implicit rotating-wave approximation: RWA Hamiltonians are separate builders (phase 2).
