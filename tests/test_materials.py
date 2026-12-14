"""Each catalogue entry reproduces values printed in a source.

n is computed the way the simulator computes it: K(lam, T) from the fill times the density
(the paired ρ for liquids and solids, the ideal gas for gases). Checks printed relative to
air (glass catalogues) are compared after dividing by the index of the air they were
measured in, at the air wavelength they are printed for.
"""

import numpy as np
import pytest

from grinray.expr import compile_state
from grinray.materials import CATALOGUE, R_GAS, disperses_like

KEYS = sorted(CATALOGUE)
ORIGIN = np.zeros((1, 3))


def value(text, lam, T, p=101325.0):
    f = compile_state(text, lam)
    return f.evaluate(ORIGIN, np.array([T]), np.array([p]))[0][0]


def n_model(e, lam, T, p=101325.0):
    k = value(e.fill()["K"], lam, T, p)
    rho = value(e.rho_formula, lam, T, p) if e.rho_formula else p * e.molar_mass / (R_GAS * T)
    L = k * rho
    return np.sqrt((1 + 2 * L) / (1 - L))


def n_air(lam_vac, T, p):
    return n_model(CATALOGUE["air"], lam_vac, T, p)


def n_as_printed(e, c, lam):
    if not c.relative_to_air:
        return n_model(e, lam, c.T, c.p)
    lam_vac = lam * n_air(lam, c.T, c.p)  # printed for the air wavelength
    return n_model(e, lam_vac, c.T, c.p) / n_air(lam_vac, c.T, c.p)


CHECKS = [(k, i) for k in KEYS for i in range(len(CATALOGUE[k].checks))]


@pytest.mark.parametrize(("key", "i"), CHECKS)
def test_entry_reproduces_the_values_printed_in_a_source(key, i):
    e = CATALOGUE[key]
    c = e.checks[i]
    if c.T2:  # mean dn/dT over [T, T2] (data-sheet dn/dT tables)
        hot = type(c)(**{**c.__dict__, "T": c.T2})
        got = (n_as_printed(e, hot, c.lam) - n_as_printed(e, c, c.lam)) / (c.T2 - c.T)
    else:
        got = n_as_printed(e, c, c.lam)
        if c.lam2:  # dispersion n(lam) − n(lam2)
            got -= n_as_printed(e, c, c.lam2)
    print(f"\n[{key}] {c.what}: {got:.9g}, printed {c.value:.9g} (tol {c.tol:.1e})")
    assert got == pytest.approx(c.value, abs=c.tol)


@pytest.mark.parametrize("key", KEYS)
def test_k_times_reference_density_gives_the_catalogue_index(key):
    e = CATALOGUE[key]
    T = next(r for r in e.valid if r.var == "T").min
    lam = next(r for r in e.valid if r.var == "lam").min * 1.5
    rho = value(e.rho_formula, lam, T) if e.rho_formula else e.rho_ref
    L = value(e.fill()["K"], lam, T) * rho
    n_formula = value(e.n_formula, lam, T)
    assert np.sqrt((1 + 2 * L) / (1 - L)) == pytest.approx(n_formula, abs=1e-12)


@pytest.mark.parametrize("key", KEYS)
def test_every_fill_states_lam_and_T_ranges(key):
    fill = CATALOGUE[key].fill()
    assert {r["var"] for r in fill["K_valid"]} >= {"lam", "T"}
    assert fill["K_source"]


def test_nbk7_d_line_and_abbe_number_relative_to_air():
    e = CATALOGUE["nbk7"]
    c = e.checks[0]
    nF, nd, nC = (n_as_printed(e, c, lam) for lam in (486.1327e-9, 587.5618e-9, 656.2725e-9))
    print(f"\n[N-BK7] n_d = {nd:.5f}, V_d = {(nd - 1) / (nF - nC):.2f}")
    assert nd == pytest.approx(1.5168, abs=1e-4)
    assert (nd - 1) / (nF - nC) == pytest.approx(64.17, abs=0.05)


def test_glass_index_is_absolute_so_it_exceeds_the_printed_relative_value():
    e = CATALOGUE["nbk7"]
    n_abs = n_model(e, 587.5618e-9 * 1.00027, 293.15)
    assert n_abs - 1.5168 == pytest.approx(1.5168 * 2.7e-4, abs=2e-5)


def test_disperses_like_is_zero_at_the_reference_wavelength():
    d = disperses_like("nbk7", 550e-9, 293.15)
    assert value(d["term"], 550e-9, 293.15) == pytest.approx(0, abs=1e-13)  # round-off of n ≈ 1.5
    assert value(d["term"], 486.13e-9, 293.15) > 0
    assert {r["var"] for r in d["n_valid"]} >= {"lam"}


def test_glasses_are_T_capable_and_K_rho_gives_n_at_any_T():
    for key in ("nbk7", "f2"):
        e = CATALOGUE[key]
        T_ranges = [r for r in e.valid if r.var == "T"]
        assert T_ranges and T_ranges[0].min <= 173.15 and T_ranges[0].max >= 413.15
        n20 = value(e.n_formula, 587.6e-9, 293.15)
        n60 = value(e.n_formula, 587.6e-9, 333.15)
        assert n_model(e, 587.6e-9, 333.15) == pytest.approx(n60, abs=1e-13)
        assert n60 > n20  # dn_abs/dT > 0 for both in the visible
        assert e.fill()["K_assumes_rho"] == e.rho_formula == e.fill()["rho"]
        assert e.fill()["rho_valid"] == [{"var": "T", "min": 243.15, "max": 343.15}]


def test_fused_silica_dn_dT_follows_waxler_cleek_and_rises_with_T():
    """dn/dT of fused silica is 8.6e-6/K at 20 °C and rises to 13.8e-6/K at 400 °C (Waxler &
    Cleek 1973); Toyoda & Yabe's 12.7e-6/K is only an average over 20–400 °C."""
    e = CATALOGUE["fused_silica"]
    T = next(r for r in e.valid if r.var == "T")
    lam = next(r for r in e.valid if r.var == "lam")
    assert (T.min, T.max) == (73.15, 923.15) and (lam.min, lam.max) == (400e-9, 1600e-9)
    malitson = 1.458461  # Corning HPFS 7980 check of the room-temperature entry (5e-4)
    assert n_model(e, 587.725e-9, 293.15) == pytest.approx(malitson, abs=5e-4)

    def slope(lam, T, dT=1.0):
        return (n_model(e, lam, T + dT / 2) - n_model(e, lam, T - dT / 2)) / dT

    room, hot = slope(633e-9, 293.15), slope(633e-9, 673.15)
    nbk7 = (
        n_model(CATALOGUE["nbk7"], 550e-9, 313.15) - n_model(CATALOGUE["nbk7"], 550e-9, 293.15)
    ) / 20
    print(
        f"\n[fused silica] dn/dT(633 nm) = {room:.4g} /K at 20 °C, {hot:.4g} /K at 400 °C; "
        f"at 550 nm {slope(550e-9, 293.15):.4g} /K, N-BK7 {nbk7:.4g} /K"
    )
    assert room == pytest.approx(8.53e-6, abs=0.05e-6)  # 8.58e-6 at 587.6 nm, scaled
    assert hot == pytest.approx(13.68e-6, abs=0.05e-6)
    assert 5 < slope(550e-9, 293.15) / nbk7 < 7
    assert len([c for c in e.checks if "Toyoda" in c.what]) == 11  # every point of Fig. 1


def test_sapphire_is_the_ordinary_ray_with_lange_duncan_dn_dT():
    """Sapphire n_o(λ, T) = Malitson & Dodge 1972 at 20 °C + 11.7e-6/K·(T − 20 °C)."""
    e = CATALOGUE["sapphire"]
    T = next(r for r in e.valid if r.var == "T")
    lam = next(r for r in e.valid if r.var == "lam")
    assert (T.min, T.max) == (293.15, 773.15) and (lam.min, lam.max) == (400e-9, 700e-9)
    assert "ordinary ray" in e.name and "c axis" in e.source
    for lam_ in (450e-9, 550e-9, 650e-9):
        slope = (n_model(e, lam_, 600.0) - n_model(e, lam_, 300.0)) / 300.0
        assert slope == pytest.approx(11.7e-6, abs=1e-12)
    assert n_model(e, 550e-9, 293.15) == pytest.approx(1.770446, abs=1e-6)  # Sellmeier, 20 °C
