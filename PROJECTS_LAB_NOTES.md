# Quimera.jax lab notes

### 2026-12-07 - standalone simulator

Quimera now owns its numerical implementation. Earlier entries record the original design.

### 2026-12-06 13:10 - start
Author: a new library for mixed multi-qudit and boson systems, "so we can mix qudits and bosons (like buses)", as a
hybrid type system; name Qimera.jax, from the chimera. The author created the GitHub repository. Plan written in
PLAN.md (typed sites, banded matrix-free action for bosonic operators, explicit cutoffs with truncation diagnostics,
optional excitation-number sectors, checks against analytic results, QuTiP and Qraken.jax). Open decisions in
PLAN.md section 7. Earlier history: none (new folder); the design rules come from the family (Qraken.jax and
`../PRODUCTION_READY_DEFINITION_OF_DONE.md`).

### 2026-12-06 13:20 - built on Qraken.jax
Author: "it should combine Qraken with bosons". Qimera.jax depends on Qraken.jax (registers of mixed dimensions,
contractions, propagators, Lindblad, caching) and adds the bosonic layer (typed sites, boson operators and states,
cutoffs with truncation diagnostics, banded action, excitation-number sectors, drives, Wigner/Husimi/g2). Because
Qraken.jax is the engine, the independent references are QuTiP, analytic results and dense constructions.

### 2026-12-06 13:25 - decisions of PLAN.md section 7
Author: "yes, go with your recommendations". Typed sites (qudit(d), mode(cutoff)); site 0 most significant as in the
family; first models as listed in PLAN.md section 3, first application the magnon bus in the bosonic limit. The
repository address is assumed to follow the Qraken.jax pattern and must be confirmed.

### 2026-12-06 13:30 - bosons in second quantization, cutoff per mode
Author: "bosons as operator right, full second quantization with cutoff per site". Every mode is a site in the
Fock basis with its own explicit cutoff; Hamiltonians are written with ladder operators and qudit operators as
products of local factors (PLAN.md section 1.1); several coupled modes are several mode sites; total number fixed
only through the explicit sector option; no implicit normal ordering; fermions out of scope for now.

### 2026-12-06 20:00 - renamed Quimera.jax
Author: "Quimera.jax is best" (after weighing Qimera, Qmera and Quimera). Quimera is the Spanish and Portuguese word
for the chimera. Folder renamed Qimera.jax -> Quimera.jax, import name quimerajax; PLAN.md and README.md updated. The
entries above keep the old name as written. Repository address assumed https://github.com/MarcinPlodzien/Quimera.jax;
the GitHub repository must carry the same name.

### 2026-12-06 14:55 - phase 0 done
Author: "yes" (start phase 0). Skeleton written: configuration, type_checks, pyproject.toml, CI, CONVENTIONS.md,
TO_FIX.md, CHANGELOG.md (0.0.1), CITATION.cff, LICENSE, docs/METHODS_DETAILS.md sections 1-2. Suite: 5 files, 70 tests,
all pass in double and in single precision. Decisions taken on the way, and why:
- One configuration for both libraries: quimerajax.configuration stores nothing and forwards to
  qrakenjax.configuration, because hybrid registers are Qraken.jax arrays and two precisions would mix dtypes.
  QUIMERAJAX_ and QRAKENJAX_ variables both configure it; conflicting values are refused rather than one preferred.
- The engine is pinned to Qraken.jax 0.2.0 in three places (pyproject.toml as qrakenjax==0.2.0, the CI tag,
  quimerajax.REQUIRED_QRAKENJAX_VERSION checked on import), because an engine change can change results with no
  change here. Pinning found that qrakenjax.__version__ was stale (fixed in Qraken.jax, its TO_FIX 14:40).
- Cutoff 0 refused (vacuum only, a = 0: almost always a levels-for-cutoff slip); cutoffs and qudit dimensions must be
  integers, floats refused rather than truncated.
- The quimerajax type_checks runs its configuration check before importing the engine's type_checks, so that the
  error names the QUIMERAJAX_ variables (found by a failing test).
- Fock index = photon number, ascending: recorded in CONVENTIONS.md as decided for phase 1; the spin-S bus is then
  compared through the Holstein-Primakoff pairing m = S - n.
Open: CI fails at installation until the tag v0.2.0 of Qraken.jax exists (TO_FIX 14:50). Next: phase 1.

### 2026-12-06 15:10 - cutoff 0 admitted (corrects the 14:55 entry)
Author: "if we say that we have 0 bosons per site it should correspond to just qudit system". The 14:55 refusal of
cutoff 0 is withdrawn. A mode with cutoff 0 keeps only the vacuum, a = a^dagger = n = 0, so every term on it vanishes
and the register is the qudit register alone: the first member of a cutoff series and an exact check against Qraken.jax.
Qraken.jax refuses local dimension 1 (multi_qudit.check_local_dimensions), so the hybrid layer removes cutoff-0 modes
from the register handed to the engine instead of changing Qraken.jax.

### 2026-12-06 15:40 - phase 1 done; author's additions
Author: "so do now phase 1". Written: registers (site types qudit and boson; the author's words "it is either qudit or
boson"), boson_operators, states, hybrid_register; version 0.1.0. Suite: 9 files, 192 tests, pass in double and single
precision. Checks: QuTiP for every operator and state with the same cutoff (QuTiP builds no single-level space, so
cutoff 0 is checked against the vacuum values); an independent numpy reference for random hybrid Hamiltonians with
labels, label products and matrices on random sites; both action methods, the sparse and the dense matrix; cutoff-0
registers against Qraken.jax on the qudits alone.
- Author: "make sure all options are always explicit ... dtype is preserved, not uncontrolled casting". Added
  type_checks.get_complex_scalar: coefficients, alpha and z of the other precision are refused (TypeError); real
  scalars are widened to complex (no loss). Methods (action, coherent-state truncation) have no default. Every function
  returns the configured dtype (tests in both precisions).
- The banded action is about 2 times faster than the general one (1.6-2.5 for 3,000 to 500,000 states, 2 cores), not
  the ratio of multiplications I wrote first in the docstring (42 to 4): fields and qubit bonds cost the same in both,
  and each term still passes over the whole state. Docstring corrected with the measured table.
- Author: sparse full operators should exist next to matrix-free and dense: get_sparse_matrix (SciPy, built without
  Qraken.jax, so also an independent check).
- Author's additions recorded in PLAN.md section 8: dissipation on qudits and bosons; the qudits as an open system
  after tracing out the bosons of a pure hybrid state; fixed and free total boson number; negativity and other
  measures for qudit-qudit, qudit-boson and boson-boson bipartitions; a three-rail quantum reservoir (input qubits,
  qubit reservoir, Bose-Hubbard rail; capacity against cutoff and U; N = 2 or 3 sites per rail).

### 2026-12-06 16:20 - three-rail reservoir: no couplings within the input rail
Author: "there is no couplings between input rail qubits". The input qubits interact only through the top rungs with
the reservoir rail; the reservoir rail (TFIM) and the Bose-Hubbard rail carry the intra-rail couplings. PLAN.md
section 8, item 5 updated.

### 2026-12-06 16:50 - phase 2 done (version 0.2.0)
Author: "yes, do phase 2 and then the reservoir". closed_system_dynamics (Krylov, Runge-Kutta, full matrix, dense U)
wraps the propagators of Qraken.jax and returns the top-level population of every boson after each evolution;
boson_observables; model_builders (mixed-field Ising, Bose-Hubbard, Jaynes-Cummings/Tavis-Cummings, Rabi/Dicke,
rungs). Checks: vacuum Rabi oscillation with sqrt(n + 1), exact Kerr revival at 2 pi / K, driven oscillator
converging with n_max to the exact coherent amplitude, Rabi model against qutip.sesolve (1e-8), density tensors
against U rho U^dagger, builders against QuTiP. 224 tests pass in double and single precision.
- Author: the cutoff is written n_max (all identifiers renamed); "boson occupation", not "photon number" (renamed).
- Author: qubit-boson couplings are of Jaynes-Cummings, Holstein or Rabi type, and the type is a question for the
  capacity; rung types "jaynes_cummings", "rabi", "holstein" (|up><up| (a + a^dag)) and "dispersive" (sigma^z n)
  added. The author proposes strengths lambda^x X (a + a^dag), lambda^z Z (a + a^dag), lambda^jc (a^dag s- + a s+),
  adopted for the reservoir project as three independent bottom-rung strengths.
- Author: the boson rail is H_b = -J_b sum (a^dag_i a_{i+1} + h.c.) + U/2 sum n_i (n_i - 1) + omega_0 sum n_i;
  parameters U/J_b and omega_0 (the builder's -mu n with mu = -omega_0).
- The banded action is not used inside the propagators yet (Qraken.jax propagators take terms, not an action).
