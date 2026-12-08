# Quimera.jax issue log

## 2026-12-08 - jax.scipy.linalg.expm loses up to 1e-9 just below its scaling thresholds

Found by an independent comparison of Quimera.jax with QuTiP (`_workspace/artifacts/test_results_2026-12-07` in the
Libraries folder): `get_displacement_operator(1.5 - 0.7j, 11)` differed from `qutip.displace(12, 1.5 - 0.7j)` by
1.5e-10, while QuTiP and `scipy.linalg.expm` agree to 1e-16. Cause: jax 0.12.1 chooses the number of squarings with
floor instead of ceil (`_calc_P_Q` in `jax/_src/scipy/linalg.py`) and evaluates its Pade-13 approximant at 1-norms up
to 2 theta_13, for 1-norms just below 2^k * 10.74. The same defect was fixed in Qraken.jax, Cerber.jax and SmoQ.jax
(their TO_FIX entries of 2026-12-07 17:30).

Fix: `quimerajax.matrix_exponential.expm(matrix, maximum_squarings)` chooses s = ceil(log2(||A||_1 / theta)) itself,
lets jax evaluate the Pade approximant of A / 2^s unscaled, and squares s times in a fixed-length lax.scan (one
compilation, exact derivatives in both modes). The displacement and squeezing operators (`boson_operators.py`) and the
dense Lindblad propagator (`_lindblad.py`) call it; no module of src/ calls jax.scipy.linalg.expm directly any more.

Test: `tests/test_matrix_exponential.py` (agreement with scipy below and above every threshold, tridiagonal matrices,
D and S against scipy at the reported point, reverse = forward = finite-difference derivatives with one compilation,
batches, zero matrix, and a source scan for direct calls of jax.scipy.linalg.expm).

## 2026-12-07 - standalone installation

The previous CI dependency on a Qraken release tag is closed. CI installs Quimera with its test
extra directly. Package and import-independence tests are in `tests/test_standalone.py`.
The [implementation audit](IMPLEMENTATION_AUDIT_2026-12-07.md) records the numerical findings.
