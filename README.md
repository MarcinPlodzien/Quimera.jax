<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/MarcinPlodzien/Quimera.jax/main/logo/quimera-jax-logo-dark.png">
    <img src="https://raw.githubusercontent.com/MarcinPlodzien/Quimera.jax/main/logo/quimera-jax-logo.png" alt="Quimera.jax logo" width="420">
  </picture>
</p>

# Quimera.jax

Matrix-free JAX simulator of hybrid quantum registers: qudits of any local dimension and bosonic modes, freely
mixed in one register (qudits on a bosonic bus, spin-boson and cavity models, several coupled modes). Named after
the chimera (Spanish and Portuguese quimera), a creature made of different animals.

Quimera ships its own contractions, propagators, Lindblad equation and quantum trajectories.
Runtime dependencies are JAX, jaxlib, NumPy and SciPy. QuTiP supplies test references.

## Installation

Install the package directly from GitHub:

```bash
python -m pip install "git+https://github.com/MarcinPlodzien/Quimera.jax.git"
```

Every session chooses the precision and the device before importing a physics module, for example with
`QUIMERAJAX_PRECISION=double QUIMERAJAX_DEVICE=cpu` (see below).

From a local checkout, install the package with `python -m pip install .`. To run the numerical tests:

```bash
python -m pip install ".[test]"
QUIMERAJAX_PRECISION=double QUIMERAJAX_DEVICE=cpu JAX_PLATFORMS=cpu python -m pytest -q
```

## Explicit double precision

For quantum many-body runs, choose double precision before importing physics modules. Double precision enables JAX x64, creates states and operators in `complex128`, and returns
occupations and real-valued couplings in `float64`. The environment variables above and the Python API below
select the same configuration.

```python
from quimerajax import configuration

configuration.set_precision("double")
configuration.set_device("cpu")

from quimerajax import states

vacuum = states.prepare_fock_state(0, 3)
assert vacuum.dtype == configuration.COMPLEX_DTYPE
```

Use `configuration.REAL_DTYPE` for real input arrays and `configuration.COMPLEX_DTYPE` for complex input arrays.
The library checks typed inputs against the selected precision. A Python numeric literal uses the configured dtype
in model arithmetic. Importing a physics module locks the selection for the process.

## Bosonic dissipation

For a bath with mean occupation `nbar`, the loss and pump rates are `kappa*(nbar+1)` and `kappa*nbar`.
Number dephasing at rate `gamma` damps coherence between levels m and n at rate `gamma*(m-n)**2/2`.
After choosing precision and device:

```python
from quimerajax import boson_observables, open_system_dynamics as dynamics, registers, states

reg = registers.make_register([registers.boson(7, "cavity")])
ket = states.prepare_fock_state(2, 7)
bath = dynamics.get_boson_bath_jumps(reg, "cavity", 0.4, 0.0, 0.0)
rho = ket[:, None] * ket.conj()[None, :]
out = dynamics.evolve_density_tensor(rho, [], bath, reg, 1.0, 0.01, "runge_kutta")
mean = boson_observables.get_mean_occupation(out["state"], reg, "cavity", True)
# Pure loss gives mean = 2 * exp(-0.4).
```

`evolve_trajectories` accepts a batch of kets and an explicit JAX key and returns final states
and integer counts in input-channel order. For a small-register dense reference select `"full_matrix"`.
For cutoff convergence, use `boson_observables.compare_cutoffs` on the observable of interest.

## Ground states and thermal states

`ground_states` finds the ground state and the lowest few eigenstates of a register Hamiltonian, either matrix-free
by restarted Lanczos (one action of H per Lanczos step, so registers of 10^5 to 10^6 amplitudes fit) or by full
diagonalisation of the dense matrix (exact to rounding, registers up to a few thousand amplitudes). Both return the
measured residual norm of every state, and the gap above the ground level. The Lanczos ground state and its energy
are differentiable in the coefficients, in forward and reverse mode and in batches.

```python
import jax
from quimerajax import ground_states, model_builders, registers, thermal_states

names = [f"q{k}" for k in range(10)]
reg = registers.make_register([registers.qudit(2, name) for name in names])
H = model_builders.get_mixed_field_ising_terms(reg, names, 1.0, 0.9, 0.3, "open")
start = ground_states.get_random_state(reg, jax.random.key(0))
ground = ground_states.find_ground_state_with_lanczos(H, reg, start, 40, 1e-10, 200)
# ground["energy"], ground["state"], ground["residual_norm"], ground["converged"]
exact = ground_states.find_ground_state_with_full_matrix(H, reg)
gibbs = thermal_states.prepare_thermal_state_with_full_matrix(H, reg, 2.0)       # inverse temperature 2
z = ground_states.get_local_expectation_values(gibbs["state"], reg, [("q0", "Fz")], True)
```

For a model with many trained matrix operators on one qudit, the displacement Hamiltonian and the expectation
values take the operators as one array, so the cost does not grow with the number of terms, and the gradient of the
dense ground energy is the Hellmann-Feynman rule:

```python
import jax.numpy as jnp
from quimerajax import configuration

qudit = registers.make_register([registers.qudit(8, "qudit")])
key_p, key_q, key_x = jax.random.split(jax.random.key(1), 3)
real = configuration.get_real_dtype()
p, q = jax.random.normal(key_p, (100, 8, 8), real), jax.random.normal(key_q, (100, 8, 8), real)
x = jax.random.normal(key_x, (100,), real)                                       # one value per operator

def energy(p, q, x):
    X = (0.5 * (p + p.swapaxes(1, 2)) + 0.5j * (q - q.swapaxes(1, 2))).astype(configuration.get_complex_dtype())
    H = model_builders.get_stacked_displacement_terms(qudit, "qudit", X, x)      # 1/2 sum_a (X_a - x_a)^2
    return ground_states.find_ground_state_with_full_matrix(H, qudit)["energy"]

gradient = jax.jit(jax.grad(energy, argnums=(0, 1)))(p, q, x)
```

`thermal_states` returns the Gibbs state exp(-beta H) / Z as a density tensor in the computational basis of the
register: the Boltzmann weights are diagonal in the eigenbasis of H, and the density matrix is rotated back with the
eigenvectors before any expectation value is taken. For registers too large for a density tensor,
`get_thermal_local_expectation_values` sums the expectation values of the lowest eigenstates with their weights.

## Citation and licence

If you use Quimera.jax in your work, please cite it (see also [CITATION.cff](CITATION.cff)):

```bibtex
@software{Plodzien_Quimera_jax,
  author  = {P{\l}odzie{\'n}, Marcin},
  title   = {Quimera.jax: matrix-free simulation of hybrid qudit-boson quantum registers in {JAX}},
  version = {0.1.2},
  year    = {2026},
  url     = {https://github.com/MarcinPlodzien/Quimera.jax}
}
```

Quimera.jax is released under the MIT licence; see [LICENSE](LICENSE).

[Methods](docs/METHODS_DETAILS.md) | [Implementation audit](IMPLEMENTATION_AUDIT_2026-12-07.md)
