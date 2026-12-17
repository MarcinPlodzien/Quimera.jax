"""Test configuration: quimerajax has no default precision or device, so the test session chooses them here, before
any test module imports a physics module. Double precision on the CPU, unless QUIMERAJAX_PRECISION and
QUIMERAJAX_DEVICE were set in the environment; then those apply."""
from quimerajax import configuration

if configuration.get_precision() is None:
    configuration.set_precision("double")
if configuration.get_device() is None:
    configuration.set_device("cpu")
