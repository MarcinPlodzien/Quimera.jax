# Quimera.jax: methods in detail

This document explains how Quimera.jax works and why, for a student who knows quantum mechanics but has not yet
simulated a many-body system. Each section grows with its phase of [PLAN.md](../PLAN.md); the code carries the same
explanations in its docstrings.

## 1. Precision and runtime

Quimera owns its configuration, tensor contractions and solver code. Set `QUIMERAJAX_PRECISION=double`
and `QUIMERAJAX_DEVICE=cpu`, or use `configuration.set_precision("double")` and `set_device("cpu")`
before importing physics modules. States and operators use complex128, while populations and rates
use float64. JAX's x64 switch is process-wide. The installed package needs JAX, jaxlib, NumPy and SciPy.

## 2. A bosonic mode with a cutoff

A harmonic oscillator, a cavity mode or a phonon has infinitely many levels $`|n\rangle`$, $`n = 0, 1, 2, \dots`$
(the occupation). A computer keeps finitely many, so each mode gets a cutoff $`n_{\max}`$, the largest boson
number kept, and is stored as a site of dimension $`n_{\max} + 1`$:

```
    register = (qudit(2), boson(n_max=3), qudit(3))

    site       0          1                      2
    levels     |0>,|1>    |0>,|1>,|2>,|3>        |0>,|1>,|2>
    dimension  2          4 = cutoff + 1         3          -> state tensor of shape (2, 4, 3), 24 amplitudes
```

In the kept space the annihilation operator moves weight one level down, $`\hat a|n\rangle = \sqrt n\,|n-1\rangle`$,
which puts $`\sqrt n`$ on the first upper off-diagonal of a $`(n_{\max}+1) \times (n_{\max}+1)`$ matrix. For
$`n_{\max} = 3`$:

```
              |0>  |1>    |2>    |3>
    <0|     |  0    1      0      0    |
    <1|     |  0    0    sqrt2    0    |
    <2|     |  0    0      0    sqrt3  |
    <3|     |  0    0      0      0    |
```

The truncation shows up in the canonical commutator. For the infinite oscillator $`[\hat a, \hat a^\dagger] = 1`$. In
the kept space $`\hat a^\dagger \hat a = \mathrm{diag}(0, 1, 2, 3)`$ is exact, but $`\hat a \hat a^\dagger`$ would need
the level $`|4\rangle`$ to give 4 on the last diagonal entry and gives 0 instead:

```math
\hat a\hat a^\dagger = \mathrm{diag}(1, 2, 3, 0), \qquad
[\hat a, \hat a^\dagger] = \mathrm{diag}(1, 1, 1, -3) = \mathbb 1 - (n_{\max}+1)\,|n_{\max}\rangle\langle n_{\max}| .
```

This commutator identity diagnoses a boundary in the truncated algebra. The highest-level population
measures the state at readout. A reflected wave packet can already have returned to low levels, and parity
can keep the final level empty. Compare the actual observable at multiple cutoffs.

A cutoff of 0 is admitted and has a clear meaning: the mode keeps only its vacuum, where
$`\hat a = \hat a^\dagger = \hat n = 0`$. Every term containing a ladder or number operator of that mode vanishes, the
mode stays frozen in $`|0\rangle`$, and the register is the qudit register alone. A convergence series therefore starts
at cutoff 0, the qudits without the bus. Quimera removes frozen axes from contractions and restores their
length-one dimensions in the returned state.

Cutoffs and qudit dimensions are structural integers: `int(2.7)` is 2, so a float would be truncated silently, and the
checks refuse 3.0 as well as 2.7 (tests in `tests/test_type_checks.py`).

## 3. A hybrid register and its Hamiltonian

A register lists its sites explicitly, each with a type, a size and a name. There are exactly two types: a qudit of
dimension $`d`$ (a qubit, a qutrit, a spin-$`S`$ bus with $`d = 2S + 1`$) and a boson with a cutoff. The state is a
tensor with one axis per site. Site zero is the most significant index when flattened.

```
    register = (qudit(2, "q0"), boson(10, "cavity"), qudit(2, "q1"))       state tensor psi[k0, n, k1], shape (2, 11, 2)
```

A Hamiltonian is a list of terms, each a coefficient times a product of local factors, at most one per site. A factor
is a label (`"a"`, `"adag"`, `"n"`, `"x"`, `"p"`, `"parity"` on bosons; `"Fx"`, `"Fy"`, `"Fz"`, `"F+"`, `"F-"` on
qudits),
a tuple of labels (a product on that site in the written order), or a complex matrix. The Jaynes-Cummings coupling of
qubit 0 to the cavity, $`g(\hat a^\dagger\hat\sigma^-_0 + \hat a\hat\sigma^+_0)`$, is two terms:

```
    ((("cavity", "adag"), ("q0", "F-")), g)
    ((("cavity", "a"),    ("q0", "F+")), g)
```

The register is typed, and the library checks every factor against its site: `("q0", "a")` is a TypeError, because an
annihilation operator on a qubit is a mistake, not a choice. Products on one boson are multiplied as truncated matrices
in the order written, so `("adag", "a")` is $`\hat n`$ but `("a", "adag")` is $`\hat n + 1`$ except on the top level
(section 2). Nothing is reordered for you.

For explicit dense assembly, the local factors become small matrices. Their Kronecker
product, in ascending site order, acts on the sites of the term:

```
    term   g * adag(cavity) F-(q0)
              |                      factor matrices      F- : 2 x 2       adag : 11 x 11
              v                      ascending sites      (q0, cavity) = (0, 1)
    engine (sites (0, 1), F- (x) adag  [22 x 22], g)
```

Bosons with cutoff 0 are removed from the register handed to the engine. On such a site every ladder or number operator
is the 1 x 1 zero matrix, so the term disappears; the identity and the parity are 1, so the term stays without that
factor. A register whose bosons all have cutoff 0 is therefore exactly the qudit register (tested against explicit spin matrices).

## 4. Three representations of one Hamiltonian

The same list of terms can be turned into three objects, and the choice between them is a choice of memory against
convenience:

```
    representation   function            memory for D states          use
    matrix-free      apply_hamiltonian   a few vectors of D           dynamics of large registers
    sparse matrix    get_sparse_matrix   ~ (non-zeros) x 16 bytes     SciPy solvers, checks, QuTiP comparisons
    dense matrix     get_full_matrix     D^2 x 16 bytes               small registers, tests
```

The matrix-free action never builds $`\hat H`$; it applies each term to the state tensor in turn, which is why a
register of half a million states costs a few vectors of memory. The sparse matrix is built by Kronecker products of
the local factors with identities, with SciPy, so it doubles as an independent check. The tests
compare all three, and an independent reference built from the definitions with numpy, to rounding.

## 5. The banded action: bosonic factors as shifts

A bosonic factor written with labels has very few non-zero diagonals: $`\hat a`$ has one, at offset +1, with values
$`\sqrt 1, \dots, \sqrt{n_{\max}}`$. Multiplying a state tensor by such an operator along the boson axis does not need
a matrix product. Diagonal $`k`$ maps amplitude $`n + k`$ to amplitude $`n`$, so the action is a shift of the axis by
$`k`$ times a vector of values:

```
    psi along the boson axis      [ p0     p1        p2        ...  p_nmax ]
    take from index k = 1         [ p1     p2        p3        ...  p_nmax ]
    times sqrt(1), sqrt(2), ...   [ 1*p1   sqrt2*p2  sqrt3*p3  ...  sqrt(nmax)*p_nmax ]
    pad with one zero at the end  [ ...                                       0 ]       = a psi
```

Small dense factors can share a blocked contraction. When the combined dimension exceeds 16,
large products act on individual site axes. SciPy sparse factors with more than the chosen number
of bands use coordinate gathers and segment sums. The same action runs inside matrix-free propagators.
For a repeated calculation, prepare the factors with `prepare_banded_action` and JIT the returned
function of state and coefficients. Changing a coefficient with the same shape and dtype reuses
the compiled program. See [CPU timings and storage](../IMPLEMENTATION_AUDIT_2026-12-07.md).

## 6. Time evolution and the truncation diagnostic

The dense closed-system propagator evaluates Hermitian spectral phases. Its first derivative uses
divided differences with a continuous limit for coincident energies. Matrix-free Krylov and RK4
reuse the same structured Hamiltonian action. JAX compiles one time loop with `lax.scan`.
For a ket the generator is H. For a density it is the commutator with H.

Krylov returns the sum of integrated residual bounds. For a step of duration t, terminal residual
beta and active dimension m, the bound is norm(psi) times beta times the smaller of t and
`t**m * prod(internal_betas) / m!`. This follows by successively integrating the flow into the
tail of the tridiagonal chain. It is conservative and subject to floating-point roundoff.
Reverse mode differentiates the computed projection and bound. At early invariant-subspace
breakdown the state sensitivity uses an adjoint continuation. Increasing the dimension and
checking convergence is important there. The backward pass can store intermediate Lanczos bases.

RK4 is stable on the imaginary axis for `dt * frequency <= sqrt(8)`. The largest frequency is
`max(abs(E))` for a ket and `max(E)-min(E)` for a density. The public stability-limit helper uses a
dense spectrum. Concrete closed-system calls check potentially unstable steps on registers with at most
64 states. Larger or traced problems require an explicit choice and a step-halving convergence check.
Norm or trace preservation alone does not establish accuracy or positivity.

After evolution, `top_level_populations` holds the final occupation of each highest Fock level.
`sample_cutoff_populations(step, state, register, steps, band, density)` includes the initial point
and returns histories and sampled maxima. A finite sampling interval can miss excursions.
`compare_cutoffs(observable_run, register, site, larger_n_max)` rebuilds and runs the same observable
at both cutoffs and returns both values and their absolute difference.

## Boson channels and cost

Each jump is a site, a local operator and a nonnegative rate. For a thermal bath, use the operators
a and adag with rates kappa*(nbar+1) and kappa*nbar. Number dephasing applies -gamma*(m-n)^2/2
directly to the corresponding matrix element. At the top of a truncated mode, the pump matrix
element to a higher level is zero. Loss and pump use shifts on the ket and bra axes; their
anticommutator uses diagonal weights. Other jumps use their local factors and L-dagger L.

The RK4 loop stores density tensors with D^2 entries. A trajectory batch stores kets of size D
and one jump image per active channel per trajectory. The dense reference builds a Liouvillian
with D^4 entries. `vmap` batches the independent trajectories and `lax.scan` runs the fixed steps.
Monte Carlo estimates have sampling error, and the first-order jump decision requires a time step
small compared with the inverse total jump rate. Check convergence with both batch size and step size.

## 7. Model builders

The standard models are functions that return lists of terms, with every parameter given by the caller and nothing
added that was not asked for. Qubits are written with Pauli matrices, sigma_a = 2 F_a for a = x, y, z (the spin-1/2
operators are F_a = sigma_a / 2). The Bose-Hubbard chain is

```math
\hat H_b = -t\sum_{\langle ij\rangle}(\hat a_i^\dagger\hat a_j + \hat a_j^\dagger\hat a_i)
          + \frac U2\sum_i \hat n_i(\hat n_i - 1) - \mu\sum_i \hat n_i ,
```

where an on-site energy omega_0 n_i is the same term with mu = -omega_0. Couplings between a qubit and a boson come in
named types, because they are different physics:

```
    jaynes_cummings   sigma^+ a + sigma^- a^dag     exchanges one excitation; conserves qubit excitations + occupation
    rabi              sigma^x (a + a^dag)           the full dipole coupling; no conserved number
    holstein          |up><up| (a + a^dag)          the qubit state displaces the boson; = (sigma^z + 1)(a + a^dag)/2
    dispersive        sigma^z n                     the qubit state shifts the boson frequency; no exchange
```

Each builder is checked against the same model written with QuTiP operators.

## References

- J. R. Johansson, P. D. Nation, F. Nori, QuTiP 2: A Python framework for the dynamics of open quantum systems,
  Comput. Phys. Commun. 184, 1234 (2013), https://doi.org/10.1016/j.cpc.2012.11.019 (the independent reference for
  bosonic operators, states and dynamics in the tests of the later phases).
