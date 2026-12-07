# Quimera.jax issue log

## 2026-12-07 - standalone installation

The previous CI dependency on a Qraken release tag is closed. CI installs Quimera with its test
extra directly. Package and import-independence tests are in `tests/test_standalone.py`.
The [implementation audit](IMPLEMENTATION_AUDIT_2026-12-07.md) records the numerical findings.
