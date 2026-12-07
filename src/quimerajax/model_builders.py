"""
quimerajax.model_builders
=========================

Hamiltonians of standard hybrid models as lists of terms (hybrid_register), with every parameter explicit.

Conventions
-----------
Qubits are written with Pauli matrices, sigma_a = 2 F_a and sigma^+- = F_+- (qubit index 0 is |up>, sigma_z = +1;
CONVENTIONS.md). Bosons use a, a^dagger, n with the n_max of their site. A builder only returns terms; it never adds
terms that were not asked for (no implicit rotating-wave approximation, no implicit chemical potential, no implicit
periodic boundary). Builders check that every named site has the type the model needs.

Models
------
mixed-field Ising chain   H = J sum_<ij> sigma^z_i sigma^z_j + h_x sum_i sigma^x_i + h_z sum_i sigma^z_i
                          non-integrable when both fields are non-zero; at J = 1, h_x = 0.9045, h_z = 0.809 the level
                          statistics are close to the Wigner-Dyson ones (Kim and Huse, PRL 111, 127205 (2013))
Bose-Hubbard chain        H = -t sum_<ij> (a^dag_i a_j + a^dag_j a_i) + (U/2) sum_i n_i (n_i - 1) - mu sum_i n_i
Jaynes-Cummings / Tavis-Cummings   H = omega n + (omega_q / 2) sum_j sigma^z_j + g sum_j (a^dag sigma^-_j + a sigma^+_j)
quantum Rabi / Dicke      H = omega n + (omega_q / 2) sum_j sigma^z_j + g sum_j sigma^x_j (a + a^dag)   (no RWA)
rungs                     couplings between listed pairs of sites, one type per call (RUNG_TYPES)

    chain  site_1 -- site_2 -- site_3          "open":     bonds (1,2), (2,3)
                                               "periodic": bonds (1,2), (2,3), (3,1)   (for 3 or more sites)

Contents
--------
BOUNDARIES                   ("open", "periodic")
RUNG_TYPES                   coupling types of get_rung_terms (table in its docstring)
get_mixed_field_ising_terms(register, qubit_names, coupling, transverse_field, longitudinal_field, boundary)
get_bose_hubbard_terms(register, boson_names, hopping, interaction, chemical_potential, boundary)
get_jaynes_cummings_terms(register, qubit_names, boson_name, boson_frequency, qubit_frequency, coupling)
get_rabi_terms(register, qubit_names, boson_name, boson_frequency, qubit_frequency, coupling)
get_rung_terms(register, pairs, rung_type, strength)
"""
from __future__ import annotations

from . import configuration

configuration.check_explicit_configuration(__name__)
import jax.numpy as jnp   # noqa: E402

from . import registers, type_checks   # noqa: E402
from .configuration import REAL_DTYPE   # noqa: E402

BOUNDARIES: tuple[str, ...] = ("open", "periodic")

# Pauli operators of a qubit as (label spin operators, factor): sigma_a = 2 F_a, sigma^+- = F_+-.
_PAULI = {"X": ("Fx", 2.0), "Y": ("Fy", 2.0), "Z": ("Fz", 2.0), "+": ("F+", 1.0), "-": ("F-", 1.0),
          "P": (("F+", "F-"), 1.0)}                     # P = |up><up| = (1 + sigma^z)/2 = F+ F- for a qubit

RUNG_TYPES: dict = {
    # qubit - qubit
    "XX": (("X", "X"),), "YY": (("Y", "Y"),), "ZZ": (("Z", "Z"),),
    "XY": (("X", "X"), ("Y", "Y")),                                         # flip-flop XX + YY
    # qubit - boson
    "X_quadrature": (("X", "a"), ("X", "adag")),                            # sigma^x (a + a^dag)
    "Z_quadrature": (("Z", "a"), ("Z", "adag")),                            # sigma^z (a + a^dag)
    "Z_number": (("Z", "n"),),                                              # sigma^z n (dispersive)
    "jaynes_cummings": (("+", "a"), ("-", "adag")),                         # sigma^+ a + sigma^- a^dag
    # the same couplings under the names of the models they come from
    "rabi": (("X", "a"), ("X", "adag")),                                    # sigma^x (a + a^dag), no RWA
    "holstein": (("P", "a"), ("P", "adag")),                                # |up><up| (a + a^dag)
    "dispersive": (("Z", "n"),),                                            # sigma^z n
}
"""Rung types: tuples of (operator on the first site, operator on the second site), summed with one strength.
Upper-case letters are Pauli operators of a qubit; a, adag, n are boson labels."""


def _check_names(register, names, site_type: str, argument: str) -> list:
    names = list(names)
    for index, name in enumerate(names):
        site = registers.get_site(register, name)
        names[index] = site.name
        if site.site_type != site_type:
            raise TypeError(f"{argument}: site {site.name!r} is a {site.site_type}, the model needs a {site_type}")
        if site_type == "qudit" and site.local_dimension != 2:
            raise ValueError(f"{argument}: site {site.name!r} has dimension {site.local_dimension}; the model is "
                             "written for qubits (Pauli matrices)")
    if len(set(names)) != len(names):
        raise ValueError(f"{argument}: repeated names {names}")
    return names


def _get_bonds(names, boundary) -> list:
    if boundary not in BOUNDARIES:
        raise ValueError(f"boundary must be one of {BOUNDARIES}, got {boundary!r}")
    bonds = list(zip(names[:-1], names[1:]))
    if boundary == "periodic":
        if len(names) < 3:
            raise ValueError("a periodic chain needs at least 3 sites (2 sites would count the bond twice)")
        bonds.append((names[-1], names[0]))
    return bonds


def _pauli_factor(name, letter):
    label, factor = _PAULI[letter]
    return (name, label), factor


def _real(value, name):
    """Convert validated real couplings before computing signs and scale factors."""
    type_checks.check_real_scalar(value, name)
    return jnp.asarray(value, dtype=REAL_DTYPE)


def get_mixed_field_ising_terms(register, qubit_names, coupling, transverse_field, longitudinal_field,
                                boundary) -> list:
    """J sum_<ij> sigma^z_i sigma^z_j + h_x sum_i sigma^x_i + h_z sum_i sigma^z_i on the listed qubits, in order.

    Parameters
    ----------
    register : a tuple from registers.make_register
    qubit_names : names (or indices) of qubit sites, in chain order
    coupling, transverse_field, longitudinal_field : real J, h_x, h_z
    boundary : "open" or "periodic"
    """
    names = _check_names(register, qubit_names, "qudit", "qubit_names")
    coupling = _real(coupling, "coupling")
    transverse_field = _real(transverse_field, "transverse_field")
    longitudinal_field = _real(longitudinal_field, "longitudinal_field")
    terms = []
    for first, second in _get_bonds(names, boundary):
        (f1, c1), (f2, c2) = _pauli_factor(first, "Z"), _pauli_factor(second, "Z")
        terms.append(((f1, f2), coupling * c1 * c2))
    for name in names:
        factor, scale = _pauli_factor(name, "X")
        terms.append(((factor,), transverse_field * scale))
        factor, scale = _pauli_factor(name, "Z")
        terms.append(((factor,), longitudinal_field * scale))
    return terms


def get_bose_hubbard_terms(register, boson_names, hopping, interaction, chemical_potential, boundary) -> list:
    """-t sum_<ij> (a^dag_i a_j + h.c.) + (U/2) sum_i n_i (n_i - 1) - mu sum_i n_i on the listed bosons, in order.

    Parameters
    ----------
    register : a tuple from registers.make_register
    boson_names : names (or indices) of boson sites, in chain order (one site: no hopping)
    hopping, interaction, chemical_potential : real t, U, mu
    boundary : "open" or "periodic"

    n_i (n_i - 1) is written as the label product ("adag", "adag", "a", "a"), exact in the truncated space.
    """
    names = _check_names(register, boson_names, "boson", "boson_names")
    hopping, interaction = _real(hopping, "hopping"), _real(interaction, "interaction")
    chemical_potential = _real(chemical_potential, "chemical_potential")
    terms = []
    for first, second in _get_bonds(names, boundary):
        terms.append((((first, "adag"), (second, "a")), -hopping))
        terms.append((((first, "a"), (second, "adag")), -hopping))
    for name in names:
        terms.append((((name, ("adag", "adag", "a", "a")),), 0.5 * interaction))
        terms.append((((name, "n"),), -chemical_potential))
    return terms


def _qubits_and_mode(register, qubit_names, boson_name, boson_frequency, qubit_frequency):
    names = _check_names(register, qubit_names, "qudit", "qubit_names")
    _check_names(register, [boson_name], "boson", "boson_name")
    terms = [(((boson_name, "n"),), _real(boson_frequency, "boson_frequency"))]
    for name in names:
        factor, scale = _pauli_factor(name, "Z")
        terms.append(((factor,), 0.5 * _real(qubit_frequency, "qubit_frequency") * scale))
    return names, terms


def get_jaynes_cummings_terms(register, qubit_names, boson_name, boson_frequency, qubit_frequency,
                              coupling) -> list:
    """omega n + (omega_q / 2) sum_j sigma^z_j + g sum_j (a^dag sigma^-_j + a sigma^+_j): Jaynes-Cummings for one
    qubit, Tavis-Cummings for several. The rotating-wave form; the full form is get_rabi_terms."""
    names, terms = _qubits_and_mode(register, qubit_names, boson_name, boson_frequency, qubit_frequency)
    coupling = _real(coupling, "coupling")
    for name in names:
        terms.append((((boson_name, "adag"), (name, "F-")), coupling))
        terms.append((((boson_name, "a"), (name, "F+")), coupling))
    return terms


def get_rabi_terms(register, qubit_names, boson_name, boson_frequency, qubit_frequency, coupling) -> list:
    """omega n + (omega_q / 2) sum_j sigma^z_j + g sum_j sigma^x_j (a + a^dag): the quantum Rabi model for one qubit,
    the Dicke model for several, without the rotating-wave approximation."""
    names, terms = _qubits_and_mode(register, qubit_names, boson_name, boson_frequency, qubit_frequency)
    coupling = _real(coupling, "coupling")
    for name in names:
        factor, scale = _pauli_factor(name, "X")
        terms.append((((boson_name, "a"), factor), coupling * scale))
        terms.append((((boson_name, "adag"), factor), coupling * scale))
    return terms


def get_rung_terms(register, pairs, rung_type, strength) -> list:
    """strength * sum over pairs of the coupling `rung_type` between the two sites of each pair.

    Parameters
    ----------
    register : a tuple from registers.make_register
    pairs : [(first name, second name), ...]; the first site is a qubit, the second a qubit or a boson as the type
            requires
    rung_type : a key of RUNG_TYPES:
                    "XX", "YY", "ZZ", "XY"        qubit-qubit, sigma^a sigma^b (XY = XX + YY)
                    "X_quadrature"                qubit-boson, sigma^x (a + a^dag)
                    "Z_quadrature"                qubit-boson, sigma^z (a + a^dag)
                    "Z_number"                    qubit-boson, sigma^z n
                    "jaynes_cummings"             qubit-boson, sigma^+ a + sigma^- a^dag (excitation-conserving)
                    "rabi"                        qubit-boson, sigma^x (a + a^dag) (= "X_quadrature")
                    "holstein"                    qubit-boson, |up><up| (a + a^dag) = (1 + sigma^z)/2 (a + a^dag),
                                                  the occupation of the qubit displaces the boson (Holstein 1959)
                    "dispersive"                  qubit-boson, sigma^z n (= "Z_number")
    strength : real coupling constant
    """
    if rung_type not in RUNG_TYPES:
        raise ValueError(f"rung_type must be one of {tuple(RUNG_TYPES)}, got {rung_type!r}")
    strength = _real(strength, "strength")
    products = RUNG_TYPES[rung_type]
    second_is_boson = products[0][1] in ("a", "adag", "n")
    terms = []
    for pair in pairs:
        if len(pair) != 2:
            raise ValueError(f"a pair must be (first, second), got {pair!r}")
        first, second = pair
        first, = _check_names(register, [first], "qudit", "pairs (first site)")
        second, = _check_names(register, [second], "boson" if second_is_boson else "qudit", "pairs (second site)")
        if first == second:
            raise ValueError(f"a rung needs two distinct sites, got {pair!r}")
        for first_operator, second_operator in products:
            factor, scale = _pauli_factor(first, first_operator)
            if second_is_boson:
                terms.append(((factor, (second, second_operator)), strength * scale))
            else:
                other, other_scale = _pauli_factor(second, second_operator)
                terms.append(((factor, other), strength * scale * other_scale))
    return terms
