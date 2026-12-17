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

Quimera 0.2.0 ships its own contractions, propagators, Lindblad equation and quantum trajectories.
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

[Methods](docs/METHODS_DETAILS.md) | [Implementation audit](IMPLEMENTATION_AUDIT_2026-12-07.md)
