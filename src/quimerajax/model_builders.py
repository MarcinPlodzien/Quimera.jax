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
displacement Hamiltonian  H(x) = (1/2) sum_a (X_a - x_a)^2 for Hermitian operators X_a given as sums of terms and
                          real numbers x_a (an image with one value per operator); expanded into ordinary terms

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
get_displacement_terms(register, pixel_operators, image)
get_stacked_displacement_terms(register, site, operators, image)
"""
from __future__ import annotations

from . import configuration

configuration.check_explicit_configuration(__name__)
import jax.numpy as jnp   # noqa: E402

from . import hybrid_register, registers, type_checks   # noqa: E402
from .configuration import COMPLEX_DTYPE, REAL_DTYPE   # noqa: E402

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


def _get_product_of_factors(register, first, second) -> tuple:
    """The factors of T_first T_second for two terms given as ((site index, factor), ...): on a site that both terms
    act on, the product of the two local factors in this order; labels stay labels, so bosonic factors stay banded."""
    second = dict(second)
    product = []
    for index, factor in first:
        if index in second:
            other = second.pop(index)
            if hybrid_register._is_label_factor(factor) and hybrid_register._is_label_factor(other):
                as_tuple = [(labels,) if isinstance(labels, str) else tuple(labels) for labels in (factor, other)]
                factor = as_tuple[0] + as_tuple[1]
            else:
                factor = (hybrid_register.get_local_factor_matrix(register, index, factor)
                          @ hybrid_register.get_local_factor_matrix(register, index, other))
        product.append((index, factor))
    product.extend(second.items())
    return tuple(sorted(product, key=_get_first))


def _get_first(pair):
    return pair[0]


def get_displacement_terms(register, pixel_operators, image) -> list:
    """H(x) = (1/2) sum_a (X_a - x_a 1)^2 as ordinary terms, for operators X_a and real values x_a.

    Parameters
    ----------
    register : a tuple from registers.make_register
    pixel_operators : sequence over a of the operator X_a, each a list of terms [(factors, coefficient), ...]
                      (hybrid_register) whose sum is X_a; X_a must be Hermitian for H to be Hermitian
    image : real array (number of operators,), the values x_a, in the units of the X_a; may be traced

    Returns
    -------
    list of terms. The square is expanded,

        (1/2)(X_a - x_a)^2 = (1/2) sum_{s,t} c_s c_t T_s T_t - x_a sum_s c_s T_s + x_a^2 / 2 ,   X_a = sum_s c_s T_s ,

    with T_s T_t the product of the local factors (on a shared site the product of the two factors, in this
    order). The terms of the expansion that act on one qudit alone, -x_a c_s T_s and (1/2) c_s c_t T_s T_t with
    T_s and T_t on that qudit, are summed into one matrix on that qudit, each sum one contraction, so their number
    does not enter the cost of a solver (one qudit with any number of matrices X_a gives two terms). Terms on
    several sites and terms on a boson stay separate, the latter so that label factors stay banded. The constant
    sum_a x_a^2 / 2 is one identity term on the first site. The image enters the coefficients and the entries of
    the summed matrices, never the structure of the terms, so a compiled solver is reused for every image. The
    operators may be traced as well (trained matrices). For many operators on one qudit use
    get_stacked_displacement_terms, which takes them as one array: a list of several hundred matrices cut out of
    one traced array costs a time quadratic in their number in reverse mode, before this function sees them.
    """
    pixel_operators = list(pixel_operators)
    dtype = getattr(image, "dtype", None)
    if dtype is None or jnp.dtype(dtype) != jnp.dtype(REAL_DTYPE) or jnp.shape(image) != (len(pixel_operators),):
        raise TypeError(f"image must be an array of dtype {jnp.dtype(REAL_DTYPE)} and shape "
                        f"({len(pixel_operators)},), one value per operator")
    if not pixel_operators:
        raise ValueError("pixel_operators must list at least one operator")
    qudit_sites = set(registers.get_qudit_site_indices(register))
    terms = []
    linear = {}      # qudit index -> [(coefficient, matrix), ...] of the terms -x_a c_s T_s on that qudit alone
    squares = {}     # qudit index -> [(coefficient, first matrix, second matrix), ...] of (1/2) c_s c_t T_s T_t
    for pixel, operator_terms in enumerate(pixel_operators):
        checked = [hybrid_register._get_checked_term(term, register)
                   for term in hybrid_register._check_terms(operator_terms)]
        if not checked:
            raise ValueError(f"operator {pixel} has no terms")
        matrices = [hybrid_register.get_local_factor_matrix(register, factors[0][0], factors[0][1])
                    if len(factors) == 1 and factors[0][0] in qudit_sites else None for factors, _ in checked]
        for (factors, coefficient), matrix in zip(checked, matrices):
            if matrix is None:
                terms.append((factors, -image[pixel] * coefficient))
            else:
                linear.setdefault(factors[0][0], []).append((-image[pixel] * coefficient, matrix))
            for (other_factors, other_coefficient), other_matrix in zip(checked, matrices):
                if matrix is not None and other_matrix is not None and factors[0][0] == other_factors[0][0]:
                    squares.setdefault(factors[0][0], []).append((0.5 * coefficient * other_coefficient, matrix,
                                                                  other_matrix))
                else:
                    terms.append((_get_product_of_factors(register, factors, other_factors),
                                  0.5 * coefficient * other_coefficient))
    for index in sorted(linear):
        terms.append((((index, _get_sum_of_products(squares[index]) + _get_sum_of_matrices(linear[index])),), 1.0))
    terms.append((((0, "identity"),), 0.5 * jnp.sum(image * image)))
    return terms


def _get_sum_of_matrices(weighted) -> jnp.ndarray:
    """sum_n c_n M_n for [(c_n, M_n), ...] as one contraction."""
    coefficients = jnp.stack([jnp.asarray(coefficient, dtype=COMPLEX_DTYPE) for coefficient, _ in weighted])
    return jnp.einsum("n,nij->ij", coefficients, jnp.stack([matrix for _, matrix in weighted]))


def _get_sum_of_products(weighted) -> jnp.ndarray:
    """sum_n c_n A_n B_n for [(c_n, A_n, B_n), ...] as one contraction."""
    coefficients = jnp.stack([jnp.asarray(coefficient, dtype=COMPLEX_DTYPE) for coefficient, _, _ in weighted])
    return jnp.einsum("n,nij,njk->ik", coefficients, jnp.stack([first for _, first, _ in weighted]),
                      jnp.stack([second for _, _, second in weighted]))


def get_stacked_displacement_terms(register, site, operators, image) -> list:
    """H(x) = (1/2) sum_a (X_a - x_a 1)^2 for operators X_a on one qudit, given as one stacked array.

    Parameters
    ----------
    register : a tuple from registers.make_register
    site : index or name of a qudit site, the site of every X_a
    operators : complex array (A, d, d), d the dimension of the site; operators[a] = X_a, Hermitian for H to be
                Hermitian; may be traced (trained operators)
    image : real array (A,), the values x_a, in the units of the X_a; may be traced

    Returns
    -------
    list of two terms, the same operator as get_displacement_terms gives for these X_a:

        (1/2) sum_a X_a^2 - sum_a x_a X_a      one matrix on the site, each sum one contraction over a
        sum_a x_a^2 / 2                        one identity term on the first site

    The cost does not depend on the number of terms seen by a solver, and the structure of the terms is the same
    for every image and every set of operators, so a compiled solver is reused.
    """
    index = registers._get_index(register, site)
    site_object = registers.get_site(register, index)
    if site_object.site_type != "qudit":
        raise TypeError(f"site {site_object.name!r} must be a qudit")
    stack = type_checks.check_complex_array(operators, "operators")
    dimension = site_object.local_dimension
    if stack.ndim != 3 or stack.shape[0] < 1 or stack.shape[1:] != (dimension, dimension):
        raise ValueError(f"operators must have shape (A, {dimension}, {dimension}) with A >= 1, got {stack.shape}")
    dtype = getattr(image, "dtype", None)
    if dtype is None or jnp.dtype(dtype) != jnp.dtype(REAL_DTYPE) or jnp.shape(image) != (stack.shape[0],):
        raise TypeError(f"image must be an array of dtype {jnp.dtype(REAL_DTYPE)} and shape ({stack.shape[0]},), "
                        "one value per operator")
    matrix = (0.5 * jnp.einsum("nij,njk->ik", stack, stack)
              - jnp.einsum("n,nij->ij", image.astype(COMPLEX_DTYPE), stack))
    return [(((index, matrix),), 1.0), (((0, "identity"),), 0.5 * jnp.sum(image * image))]
