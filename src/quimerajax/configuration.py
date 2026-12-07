"""Explicit precision and placement for Quimera. Choose both before importing physics modules."""
from __future__ import annotations

import os

import jax
import jax.numpy as jnp
from jax._src import xla_bridge   # backends_are_initialized(): whether jax_platforms can still take effect

PRECISIONS: tuple[str, ...] = ("double", "single")
"""Admissible precisions."""

DEVICES: tuple[str, ...] = ("default", "cpu", "gpu")
"""Admissible devices."""

DTYPES_OF_PRECISION: dict = {
    "double": (jnp.complex128, jnp.float64),
    "single": (jnp.complex64, jnp.float32),
}
"""(complex dtype, real dtype) of each precision. The only place in quimerajax where dtypes are written down: every
other module, test and example takes them from COMPLEX_DTYPE and REAL_DTYPE below (author, 2026-12-05: dtypes are
defined in one place, the configuration, and imported from there everywhere)."""

COMPLEX_DTYPE = None
"""dtype of every state and operator: jnp.complex128 in double, jnp.complex64 in single precision; None until
set_precision is called. Physics modules import it with `from .configuration import COMPLEX_DTYPE, REAL_DTYPE` right
after check_explicit_configuration(__name__); the precision cannot change after that import (set_precision raises),
so the imported name never goes stale."""

REAL_DTYPE = None
"""dtype of real arrays (angles, rates, populations): jnp.float64 in double, jnp.float32 in single precision; None
until set_precision is called."""
# Value of the JAX option jax_platforms for each device. "cuda,cpu" lists the GPU first, which makes it the default
# backend, and keeps the CPU backend for explicit host transfers. "default" restores the value found when this module
# was imported (empty, or what the user set through the JAX_PLATFORMS environment variable).
_ORIGINAL_PLATFORMS = jax.config.jax_platforms
_PLATFORMS_OF_DEVICE = {"default": _ORIGINAL_PLATFORMS, "cpu": "cpu", "gpu": "cuda,cpu"}
_TOLERANCE_OF_PRECISION = {"double": 1e-9, "single": 1e-4}

_current_settings = {"precision": None, "device": None}
# Physics modules imported so far, mapped to the precision valid when they were imported
# (filled by check_explicit_configuration).
_imported_physics_modules: dict[str, str] = {}


def _check_choice(value: str, admissible: tuple[str, ...], name: str) -> str:
    """Return `value` in lower case, or raise ValueError if it is not one of `admissible`."""
    normalised = str(value).strip().lower()
    if normalised not in admissible:
        raise ValueError(f"{name} must be one of {admissible}, got {value!r}")
    return normalised


def set_precision(precision: str) -> None:
    """Choose the floating-point precision: "double" (complex128/float64) or "single" (complex64/float32).

    Parameters
    ----------
    precision : "double" or "single"

    Behaviour: enables JAX's 64-bit mode for "double" and disables it for "single" (jax_enable_x64), so that arrays
    created without an explicit dtype follow the same precision. Calling it again with the current precision is always
    allowed.

    Raises
    ------
    ValueError if `precision` is not admissible.
    RuntimeError if a quimerajax physics module has already been imported with another precision (module header).
    """
    precision = _check_choice(precision, PRECISIONS, "precision")
    conflicting = [name for name, imported_precision in _imported_physics_modules.items()
                   if imported_precision != precision]
    if conflicting:
        raise RuntimeError(
            f"cannot switch quimerajax to {precision} precision: the modules {conflicting} were already imported in "
            f"{_imported_physics_modules[conflicting[0]]} precision. Fix the precision before importing them, with "
            "quimerajax.configuration.set_precision or the environment variable QUIMERAJAX_PRECISION.")
    global COMPLEX_DTYPE, REAL_DTYPE
    _current_settings["precision"] = precision
    COMPLEX_DTYPE, REAL_DTYPE = DTYPES_OF_PRECISION[precision]
    jax.config.update("jax_enable_x64", precision == "double")


def set_device(device: str) -> None:
    """Choose where JAX computes: "cpu", "gpu" or "default" (JAX chooses).

    Parameters
    ----------
    device : "cpu", "gpu" or "default"

    Behaviour: if JAX has not yet initialised its backends, sets jax_platforms ("cpu", "cuda,cpu", or for "default"
    the value it had before quimerajax was imported, so that a JAX_PLATFORMS environment variable is respected),
    which decides which backends are loaded at the first computation. If the backends are already initialised,
    sets jax_default_device instead (the platform name "cpu" or "gpu", or None for "default"), which places new
    arrays and computations on that device. With "gpu" and no usable CUDA device JAX raises at the first
    computation (before initialisation) or here (after it).

    Raises ValueError if `device` is not admissible.
    """
    device = _check_choice(device, DEVICES, "device")
    if not xla_bridge.backends_are_initialized():
        jax.config.update("jax_platforms", _PLATFORMS_OF_DEVICE[device])
        _current_settings["device"] = device
        return
    # Backends already loaded: jax_platforms would be ignored, so only the default placement is changed.
    if device == "default":
        jax.config.update("jax_default_device", None)
    else:
        jax.devices(device)                                  # raises RuntimeError if the platform is unavailable
        jax.config.update("jax_default_device", device)
    _current_settings["device"] = device


def check_explicit_configuration(module_name: str) -> None:
    """Raise RuntimeError, naming the two ways of choosing, unless both precision and device have been set; otherwise
    record `module_name` as imported with the current precision.

    Parameters
    ----------
    module_name : name of the importing physics module (its __name__)

    Called on import by every physics module of quimerajax.
    """
    missing = [name for name in ("precision", "device") if _current_settings[name] is None]
    if missing:
        raise RuntimeError(
            f"{module_name} needs an explicit choice of {' and '.join(missing)} before it is imported. Either set the "
            "environment variables QUIMERAJAX_PRECISION (double | single) and QUIMERAJAX_DEVICE (default | cpu | gpu) "
            "before starting Python, or call quimerajax.configuration.set_precision(...) and "
            "quimerajax.configuration.set_device(...) before importing any other quimerajax module.")
    _imported_physics_modules[module_name] = _current_settings["precision"]


def get_precision() -> str | None:
    """Current precision, "double" or "single" (None before a choice)."""
    return _current_settings["precision"]


def get_device() -> str | None:
    """Current device choice, "default", "cpu" or "gpu" (None before a choice; the request, while
    get_configuration_description lists the devices actually available)."""
    return _current_settings["device"]


def get_complex_dtype():
    """dtype of complex arrays (states, operators): jnp.complex128 in double, jnp.complex64 in single precision."""
    return COMPLEX_DTYPE


def get_real_dtype():
    """dtype of real arrays (angles, rates, populations): jnp.float64 in double, jnp.float32 in single precision."""
    return REAL_DTYPE


def get_numerical_tolerance() -> float:
    """Absolute tolerance of numerical identity checks (linear independence in the Lie closure, integer eigenvalue
    differences in the parameter-shift rule): 1e-9 in double and 1e-4 in single precision, about 1e7 and 1e3 times the
    machine epsilon."""
    return _TOLERANCE_OF_PRECISION[_current_settings["precision"]]


def get_configuration_description() -> dict:
    """Short description of the configuration, a dict with the keys

        precision, complex_dtype, real_dtype, device (the request), default_backend, available_devices,
        jax_version.

    Note: listing the devices initialises the JAX backends, after which jax_platforms can no longer change; call it
    after set_device.
    """
    from . import __version__
    return {
        "quimerajax_version": __version__,
        "precision": get_precision(),
        "complex_dtype": jnp.dtype(get_complex_dtype()).name,
        "real_dtype": jnp.dtype(get_real_dtype()).name,
        "device": get_device(),
        "default_backend": jax.default_backend(),
        "available_devices": [str(device) for device in jax.devices()],
        "jax_version": jax.__version__,
    }


# ------------------------------------------------------------------------------------------------- import-time choice
# The environment variables are read once, when quimerajax is first imported (quimerajax/__init__.py imports this module).
# Without them nothing is chosen, and the physics modules refuse to import until both setters have been called.
if "QUIMERAJAX_PRECISION" in os.environ:
    set_precision(os.environ["QUIMERAJAX_PRECISION"])
if "QUIMERAJAX_DEVICE" in os.environ:
    set_device(os.environ["QUIMERAJAX_DEVICE"])
