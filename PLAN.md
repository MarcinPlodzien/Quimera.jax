# Quimera.jax: plan (2026-12-06)

Quimera.jax (import name `quimerajax`; quimera is the Spanish and Portuguese word for the chimera, a creature made of
different animals) is a matrix-free JAX simulator of hybrid quantum registers: qudits of any local dimension and bosonic
modes, freely mixed in one register. Typical systems:

- qubits or qudits coupled through a bosonic bus: a cavity or resonator (circuit and cavity QED), a phonon mode
  (trapped ions), a magnon mode (the Holstein-Primakoff limit of the spin-S buses of the magnon-bus project);
- spin-boson, Rabi, Jaynes-Cummings, Tavis-Cummings and Dicke models, with and without the rotating-wave
  approximation;
- several modes coupled to each other (beam splitters, two-mode squeezing, cross-Kerr) and to qudits;
- the same register with a spin-S bus (a qudit of dimension 2S + 1) and with a bosonic bus, so that the two can be
  compared on equal footing.

The author revised the architecture on 2026-12-07. Quimera owns its numerical kernels and package
configuration. Version 0.2.0 includes mixed registers, dense and sparse Hamiltonians, banded propagation,
density-matrix Lindblad evolution and counted quantum trajectories. The tables below also include
future work such as symmetry sectors, steady-state solvers and phase-space observables.

## 1. The register: typed sites

A register is an explicit, ordered list of typed sites. Nothing is inferred.

```
    register = (qudit(2), qudit(3), boson(n_max=20), qudit(2))
                 site 0    site 1    site 2            site 3
    local dimensions      (2, 3, 21, 2)        a mode with cutoff n_max has n_max + 1 Fock levels
```

- A qudit site of dimension d carries the spin language (S^x, S^y, S^z).
- A mode site with cutoff n_max carries the Fock basis |0>, ..., |n_max> and the bosonic operators a, a^dagger,
  n, x, p. The cutoff is always explicit; there is no default and no silent truncation.
- The state tensor has one axis per site (shape = local dimensions), with the register dimensions in site order.
- Site types are checked: a bosonic operator on a qudit site, or a spin operator on a mode, is a TypeError.

### 1.1 Second quantization with a cutoff per mode (author, 2026-12-06)

Bosons are described in second quantization: every bosonic mode is a site of the register in the occupation-number
(Fock) basis |n>, n = 0 .. n_max, with its own cutoff n_max (per site, explicit, possibly different for every mode).
Hamiltonians and jump operators are written with the ladder operators of the modes and the operators of the
qudits, for example

```
    H = omega a_0^dag a_0 + sum_j g_j (a_0^dag sigma_j^- + a_0 sigma_j^+)          qubits on a cavity bus
      + J (a_1^dag a_2 + a_2^dag a_1) + (U / 2) a_1^dag a_1^dag a_1 a_1            coupled modes, Kerr
```

A term is a product of local factors (a, a^dag, n, functions of n, spin or qudit operators), one per site; the
library turns each factor into the small matrix of its site (a: sqrt(n) on the first off-diagonal of an
(n_max + 1) x (n_max + 1) matrix) and the term into a contraction on those sites. Several modes with hopping
(Bose-Hubbard chains, coupled cavities) are therefore registers of several mode sites, each truncated at its own
cutoff; the total particle number is not fixed unless the excitation-number sectors (phase 5) are chosen
explicitly. Products of operators on the same mode are multiplied as truncated matrices in the written order
(normal ordering is the user's choice and is not applied implicitly); the truncation error of such products is part
of the diagnostics of section 2. Fermions are out of scope for the first version.

## 2. What is special about bosons, and how the library handles it

1. **Truncation is an approximation, and the library says so.** In a truncated mode [a, a^dagger] = 1 fails on the
   top level. Every function that evolves a mode reports the population of the top Fock levels as a truncation
   diagnostic; a convergence helper reruns at cutoff + k and reports the change. Documented in METHODS_DETAILS.md
   with the exact error of the truncated commutator.
2. **Bosonic operators are sparse and banded.** a has one non-zero diagonal (sqrt(n)), n is diagonal, a^dagger a b
   is banded. The matrix-free action uses this: a on a mode is a shift of the Fock axis times sqrt(n), costing one
   pass over the state, not d passes.
   Dense small operators (a displacement, a squeezing) still work through the general contraction.
3. **Large local dimensions.** A mode with cutoff 50 has 51 levels; the element-wise threshold of the blocked contraction
   (D_A <= 16) would always fall back to einsum. Banded operators get their own path; dense ones on a mode use the
   blocked einsum.
4. **Excitation-number conservation.** Jaynes-Cummings, Tavis-Cummings and beam-splitter Hamiltonians conserve the
   total number of excitations. An explicit, optional block representation (one block per excitation number) makes
   these models much cheaper; it is never switched on silently and is checked against the full register.
5. **Rotating frames and drives.** Time-dependent drives (piecewise-constant pulses, given frequencies) and the
   choice of frame are explicit arguments; the rotating-wave approximation is a separate Hamiltonian builder,
   never an implicit simplification.

## 3. Modules (first version)

| module | content |
|:--|:--|
| `configuration` | precision and device, explicit (as in the family) |
| `type_checks` | complex states and operators, site types, cutoffs |
| `registers` | typed sites, local dimensions, site lookup by name |
| `_spin` | local angular-momentum matrices |
| `boson_operators` | a, a^dagger, n, x, p, parity, displacement, squeezing, Kerr, beam splitter, two-mode squeezing |
| `states` | Fock, coherent, squeezed, thermal, cat and binomial states; qudit states; product states of a register |
| `hybrid_register` | typed factors, general and banded contractions, dense and CSR assembly |
| `model_builders` | Rabi, Jaynes-Cummings, Tavis-Cummings, Dicke, spin-boson, qudits on a bosonic bus, qudits on a spin-S bus |
| `closed_system_dynamics` | unitary propagators on hybrid registers, with truncation diagnostics after every evolution; time-dependent piecewise evolution for drives |
| `ground_states` | ground state and lowest eigenstates by restarted Lanczos or full diagonalisation, gap, local expectation values |
| `thermal_states` | Gibbs states in the computational basis, Boltzmann weights, thermodynamic quantities |
| `open_system_dynamics` | Lindblad dynamics with bosonic channels (boson loss, thermal bath, dephasing), trajectories with boson counting, steady states |
| `boson_observables` | occupation and its distribution, quadratures, g2, Wigner and Husimi functions, truncation diagnostics |
| `symmetry_sectors` | excitation-number blocks for number-conserving models (explicit option) |
| `reference_actions` | the naive, standard and best implementations side by side, for teaching |
| `variational` | gradients through dynamics, optimal control of drives (for example SNAP and ECD-type gates) |

## 4. How correctness is checked

- **Analytic results.** Vacuum Rabi oscillations and the sqrt(n + 1) frequencies of Jaynes-Cummings; the
  Tavis-Cummings bright state (sqrt(N) enhancement); a driven oscillator (coherent state, exact amplitude); Kerr
  collapse and revival times; the damped cavity (amplitude e^{-kappa t / 2}); the thermal steady state
  (Bose-Einstein occupation); the quantum Rabi spectrum against Braak's solution.
- **QuTiP**, which has bosonic modes, for every operator, state and propagator, with the same cutoff.
- Explicit dense NumPy Hamiltonians provide independent contraction references.

- **Cutoff convergence** as a test in its own right: results converge as the cutoff grows, at the predicted rate
  for coherent and thermal states.
- **The cross-library suite** (`SmoQ_vs_Qraken_vs_Cerber_vs_QuTiP`) gains Quimera.jax adapters.
- Adversarial inputs from the start: real dtypes refused, zero cutoff, a mode as the only site, number-conserving
  and non-conserving terms mixed, states with weight on the top level.

## 5. Design rules (the same as the family)

No default arguments; precision and device explicit; dtypes only from the configuration; quantum states complex
(TypeError otherwise); value checks outside jit (Hermiticity, cutoffs, rates, normalisation); compile once per
structure (values as arguments), time loops in lax.scan, batches by vmap, compile counts pinned by tests; ASCII
only; no traces of the tools used to write the code; CONVENTIONS.md, TO_FIX.md, CHANGELOG.md, CITATION.cff;
docs/METHODS_DETAILS.md written for newcomer students, with ASCII sketches and detailed docstrings next to the
functions; `PRODUCTION_READY_DEFINITION_OF_DONE.md` applies.

## 6. Phases

| phase | content | done when |
|:--|:--|:--|
| 0 | decisions below; repository skeleton, configuration, type checks, CI | the author has answered section 7 |
| 1 | typed mixed registers, boson operators and states, banded action | operators and actions equal QuTiP, the dense construction and the general contraction to rounding |
| 2 | closed-system dynamics, model builders, truncation diagnostics | Jaynes-Cummings, Rabi, driven oscillator analytic results reproduced |
| 3 | open systems: Lindblad, trajectories, steady states | damped cavity, thermal state, boson counting statistics |
| 4 | observables: Wigner, Husimi, g2, quadratures | Wigner functions equal QuTiP's |
| 5 | excitation-number sectors | sector results equal the full register |
| 6 | gradients and optimal control of drives | adjoint gradients equal finite differences; a cavity gate optimised |
| 7 | benchmarks against QuTiP and Dynamiqs at matched accuracy; reference_actions | tables recorded |
| 8 | notebooks for students: from one cavity to qudits on a bosonic bus | notebooks run in CI |

A natural first application: the magnon-bus question asked in the bosonic limit (qudits on a magnon mode against
qudits on a spin-S chain as S grows).

## 7. Decisions (author, 2026-12-06: "go with your recommendations")

1. Quimera owns its simulator code and installs independently of other simulators.
2. Explicit typed sites in the register: `qudit(d)` and `boson(n_max)`, checked at every use.
3. Ordering as in the family: site 0 most significant, modes placed wherever the user lists them.
4. First models: those of section 3 (Rabi, Jaynes-Cummings, Tavis-Cummings, Dicke, spin-boson, qudits on a bosonic
   bus, qudits on a spin-S bus); first application the magnon-bus question in the bosonic limit. Optomechanics and
   Bose-Hubbard sites with an impurity come after phase 8.
5. Repository address: assumed https://github.com/MarcinPlodzien/Quimera.jax (the pattern of Qraken.jax); to be
   confirmed by the author before it goes into pyproject.toml and CITATION.cff.

## 8. Additions from the author (2026-12-06), to be scheduled into the phases

1. **Dissipation on both kinds of sites** (phase 3): Lindblad channels on qudits (relaxation and dephasing) and on bosons (boson loss a, thermal pumping a^dagger, dephasing n), freely mixed in one master
   equation; trajectories for both.
2. **The qudits as an open system of a closed hybrid register** (phases 2-4): evolve the pure state of qudits and
   bosons together, then trace out the bosons to obtain the reduced density matrix of the qudits (or of any subset),
   and compare with a Lindblad description of the same qudits. A planned partial-trace function names the sites kept by type or name.
3. **Fixed and free total boson number** (phase 5): the full register (any Hamiltonian, the total number N not
   conserved: drives, squeezing, Rabi terms without RWA) is the default; the fixed-N or fixed-excitation sectors are an
   explicit option for Hamiltonians that commute with N (beam splitters, Bose-Hubbard hopping and U, Jaynes-Cummings),
   checked against the full register, and refused when a term does not conserve N.
4. **Entanglement measures for every bipartition** (phase 4): negativity and logarithmic negativity between qudits,
   between qudits and bosons, and between bosonic sites (modes), with entropies, mutual information and Schmidt
   spectra, with the boson truncation reported alongside.
5. **Application: a three-rail quantum reservoir** (after phase 3): input qubits, a qubit reservoir rail and a
   Bose-Hubbard rail, with configurable rungs; memory capacity against the boson cutoff and U (lab notes, 15:40).
   The input qubits are not coupled to each other (author, 2026-12-06): each couples only through its top rung to
   the reservoir qubit below it.
