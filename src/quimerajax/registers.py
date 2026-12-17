"""
quimerajax.registers
====================

A hybrid register is an explicit, ordered tuple of typed sites. There are exactly two site types:

    qudit(dimension, name)    a d-level system, d >= 2: a qubit, a qutrit, a spin S = (d - 1)/2 (also a spin-S bus)
    boson(n_max, name)       a bosonic mode in the Fock basis |0>, ..., |n_max>, n_max >= 0 (cavity, phonon, magnon)

Nothing is inferred: the type, the size and the name of every site are given by the caller, and every function that
puts an operator on a site checks that the operator belongs to that type of site.

    register = make_register([qudit(2, "q0"), boson(20, "cavity"), qudit(3, "q1")])

    site index          0            1                 2
    name                "q0"         "cavity"          "q1"
    type                qudit        boson             qudit
    local dimension     2            21 = n_max + 1   3            -> state tensor of shape (2, 21, 3)

Site 0 is the most significant index, as in the whole family: the flattened state vector has index
k_0 * (21 * 3) + n_1 * 3 + k_2.

Two registers: the user's and the engine's
------------------------------------------
The active-axis contractions accept local dimensions >= 2 only. A boson with cutoff 0 has local
dimension 1 (the vacuum only). Such a site is part of the user's register (its state tensor has an axis of length 1),
but it is left out of the active-axis register:

    user register      (qudit(2), boson(0), qudit(3))    shape (2, 1, 3)
    engine register    (2, 3)                            shape (2, 3)     the same numbers: an axis of length 1
                                                                          is a free reshape, not a copy

get_engine_site_indices gives the user indices of the sites that are kept, in order, and get_engine_index_of_site
the position of a user site in the engine register. Operators on a n_max-0 boson are handled by the hybrid layer
(hybrid_register): a, a^dagger and n vanish there, so terms containing them drop out.

Contents
--------
SITE_TYPES                              ("qudit", "boson")
Site                                    frozen dataclass: site_type, local_dimension, n_max (None for qudits), name
qudit(dimension, name)                  a qudit site, d >= 2
boson(n_max, name)                     a boson site, n_max >= 0
make_register(sites)                    tuple of sites; TypeError for non-sites, ValueError for an empty register,
                                        repeated names or a register without any site of dimension >= 2
get_local_dimensions(register)          (d_0, ..., d_{N-1}) of the user register, including 1 for n_max-0 bosons
get_site_index(register, name)          the index of the site with this name
get_site(register, site)                the Site at an index (checked) or with a name
get_engine_site_indices(register)       user indices of the sites of dimension >= 2
get_engine_local_dimensions(register)   local dimensions of the engine register
get_engine_index_of_site(register, site)   position of a user site in the engine register (ValueError for a
                                        n_max-0 boson, which has none)
get_boson_site_indices(register), get_qudit_site_indices(register)
"""
from __future__ import annotations

from dataclasses import dataclass

from . import configuration

configuration.check_explicit_configuration(__name__)
from . import type_checks   # noqa: E402

SITE_TYPES: tuple[str, ...] = ("qudit", "boson")
"""The two site types of a hybrid register."""


@dataclass(frozen=True)
class Site:
    """One site of a hybrid register (immutable, hashable, so a register can be a static argument under jax.jit).

    Attributes
    ----------
    site_type : "qudit" or "boson"
    local_dimension : d for a qudit, n_max + 1 for a boson
    n_max : the largest occupation kept for a boson; None for a qudit
    name : a non-empty string, unique within a register
    """
    site_type: str
    local_dimension: int
    n_max: int | None
    name: str

    def __post_init__(self):
        _check_name(self.name, "name")
        if self.site_type not in SITE_TYPES:
            raise ValueError(f"unknown site type {self.site_type!r}")
        dimension = type_checks.get_integer_label(self.local_dimension, "local_dimension")
        object.__setattr__(self, "local_dimension", dimension)
        if self.site_type == "qudit":
            type_checks.get_qudit_dimension(dimension, "dimension")
            if self.n_max is not None:
                raise ValueError("a qudit must have n_max=None")
        else:
            cutoff = type_checks.get_n_max(self.n_max, "n_max")
            if dimension != cutoff + 1:
                raise ValueError("the local dimension of a boson must be n_max + 1")
            object.__setattr__(self, "n_max", cutoff)


def _check_name(name, argument: str) -> str:
    if not isinstance(name, str) or not name:
        raise TypeError(f"{argument} must be a non-empty string, got {name!r}")
    return name


def qudit(dimension, name: str) -> Site:
    """A qudit site of dimension d >= 2 (spin S = (d - 1)/2 in the spin language).

    Parameters
    ----------
    dimension : integer d >= 2
    name : non-empty string, unique within the register

    Raises ValueError for a dimension that is not an integer >= 2, TypeError for a name that is not a string.
    """
    return Site("qudit", dimension, None, name)


def boson(n_max, name: str) -> Site:
    """A bosonic mode kept in the Fock levels |0>, ..., |n_max> (local dimension n_max + 1).

    Parameters
    ----------
    n_max : integer >= 0, the largest occupation kept; 0 keeps the vacuum only (the mode is frozen and the
             register behaves as the qudits alone)
    name : non-empty string, unique within the register

    Raises ValueError for an n_max that is not an integer >= 0, TypeError for a name that is not a string.
    """
    n_max = type_checks.get_n_max(n_max, "n_max")
    return Site("boson", n_max + 1, n_max, name)


def make_register(sites) -> tuple[Site, ...]:
    """The register as a tuple of sites, after checking it.

    Parameters
    ----------
    sites : a sequence of Site objects (made by qudit and boson)

    Raises
    ------
    TypeError if an element is not a Site.
    ValueError for an empty register, repeated names, or a register in which no site has dimension >= 2 (only
    n_max-0 bosons: nothing to simulate).
    """
    register = tuple(sites)
    for index, site in enumerate(register):
        if not isinstance(site, Site):
            raise TypeError(f"sites[{index}] must be a Site made by qudit(...) or boson(...), got {site!r}")
    if not register:
        raise ValueError("a register needs at least one site")
    names = [site.name for site in register]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"site names must be unique, repeated: {repeated}")
    if not any(site.local_dimension >= 2 for site in register):
        raise ValueError("a register needs at least one site of dimension >= 2 (a qudit, or a boson with n_max >= 1)")
    return register


def _check_register(register) -> tuple[Site, ...]:
    if not isinstance(register, tuple) or not register or not all(isinstance(site, Site) for site in register):
        raise TypeError(f"register must be a tuple of sites made by make_register, got {register!r}")
    return register


def get_local_dimensions(register) -> tuple[int, ...]:
    """(d_0, ..., d_{N-1}), the shape of a state tensor of the register; 1 for a n_max-0 boson."""
    return tuple(site.local_dimension for site in _check_register(register))


def get_site_index(register, name: str) -> int:
    """The index of the site called `name`; ValueError if there is none."""
    for index, site in enumerate(_check_register(register)):
        if site.name == name:
            return index
    raise ValueError(f"no site called {name!r} in the register (names: {[site.name for site in register]})")


def get_site(register, site) -> Site:
    """The Site at index `site` (an integer, checked against the register) or with the name `site` (a string)."""
    register = _check_register(register)
    if isinstance(site, str):
        return register[get_site_index(register, site)]
    index = type_checks.get_integer_label(site, "site")
    if not 0 <= index < len(register):
        raise ValueError(f"site index {index} is outside the register of {len(register)} sites")
    return register[index]


def _get_index(register, site) -> int:
    """The index of a site given by index or name (checked)."""
    if isinstance(site, str):
        return get_site_index(register, site)
    get_site(register, site)
    return type_checks.get_integer_label(site, "site")


def get_engine_site_indices(register) -> tuple[int, ...]:
    """User indices of the sites with local dimension >= 2, in order: the sites of the engine register."""
    return tuple(index for index, site in enumerate(_check_register(register)) if site.local_dimension >= 2)


def get_engine_local_dimensions(register) -> tuple[int, ...]:
    """Local dimensions of the engine register (the user's without the n_max-0 bosons)."""
    return tuple(register[index].local_dimension for index in get_engine_site_indices(register))


def get_engine_index_of_site(register, site) -> int:
    """Position of a user site (index or name) in the engine register; ValueError for a n_max-0 boson."""
    index = _get_index(_check_register(register), site)
    kept = get_engine_site_indices(register)
    if index not in kept:
        raise ValueError(f"site {register[index].name!r} is a boson with cutoff 0 and is not part of the engine "
                         "register")
    return kept.index(index)


def get_boson_site_indices(register) -> tuple[int, ...]:
    """Indices of the boson sites."""
    return tuple(index for index, site in enumerate(_check_register(register)) if site.site_type == "boson")


def get_qudit_site_indices(register) -> tuple[int, ...]:
    """Indices of the qudit sites."""
    return tuple(index for index, site in enumerate(_check_register(register)) if site.site_type == "qudit")
