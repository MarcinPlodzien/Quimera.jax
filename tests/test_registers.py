"""Tests of quimerajax.registers: the two site types, the checks of a register, local dimensions, site lookup by index
and name, and the engine register without n_max-0 bosons."""
import pytest

from quimerajax import registers
from quimerajax.registers import boson, make_register, qudit


def test_sites_and_local_dimensions():
    register = make_register([qudit(2, "q0"), boson(20, "cavity"), qudit(3, "q1"), boson(0, "frozen")])
    assert registers.get_local_dimensions(register) == (2, 21, 3, 1)
    assert [site.site_type for site in register] == ["qudit", "boson", "qudit", "boson"]
    assert register[1].n_max == 20 and register[0].n_max is None
    assert registers.get_boson_site_indices(register) == (1, 3)
    assert registers.get_qudit_site_indices(register) == (0, 2)
    assert hash(register) == hash(make_register(list(register)))          # static argument under jit


def test_engine_register_drops_cutoff_zero_bosons():
    register = make_register([boson(0, "b0"), qudit(2, "q0"), boson(0, "b1"), boson(4, "c"), qudit(3, "q1")])
    assert registers.get_engine_site_indices(register) == (1, 3, 4)
    assert registers.get_engine_local_dimensions(register) == (2, 5, 3)
    assert [registers.get_engine_index_of_site(register, name) for name in ("q0", "c", "q1")] == [0, 1, 2]
    assert registers.get_engine_index_of_site(register, 3) == 1
    with pytest.raises(ValueError, match="cutoff 0"):
        registers.get_engine_index_of_site(register, "b1")


def test_lookup_by_name_and_index():
    register = make_register([qudit(2, "q"), boson(3, "c")])
    assert registers.get_site_index(register, "c") == 1
    assert registers.get_site(register, "c") is register[1] and registers.get_site(register, 0) is register[0]
    with pytest.raises(ValueError, match="no site called"):
        registers.get_site_index(register, "missing")
    for index in (2, -1):
        with pytest.raises(ValueError, match="outside the register"):
            registers.get_site(register, index)
    with pytest.raises(ValueError, match="must be an integer"):
        registers.get_site(register, 1.0)


@pytest.mark.parametrize("make, error", [
    (lambda: qudit(1, "q"), ValueError), (lambda: qudit(2.0, "q"), ValueError), (lambda: qudit(True, "q"), ValueError),
    (lambda: boson(-1, "b"), ValueError), (lambda: boson(3.0, "b"), ValueError), (lambda: qudit(2, ""), TypeError),
    (lambda: boson(2, 7), TypeError)])
def test_invalid_sites_are_refused(make, error):
    with pytest.raises(error):
        make()


def test_invalid_registers_are_refused():
    with pytest.raises(ValueError, match="at least one site"):
        make_register([])
    with pytest.raises(ValueError, match="unique"):
        make_register([qudit(2, "x"), boson(2, "x")])
    with pytest.raises(TypeError, match="must be a Site"):
        make_register([qudit(2, "q"), 3])
    with pytest.raises(ValueError, match="dimension >= 2"):
        make_register([boson(0, "a"), boson(0, "b")])
    with pytest.raises(TypeError, match="tuple of sites"):
        registers.get_local_dimensions([qudit(2, "q")])
