"""The Equation-of-state menu: each fill is a valid ρ(T, p) with ranges and a source."""

import numpy as np
import pytest

from grinray.build import build
from grinray.eos import EOS, linear_expansion_params, linear_in_T
from grinray.expr import compile_state
from grinray.materials import CATALOGUE, R_GAS, linear_expansion
from grinray.spec import SimulationSpec, load_preset

ORIGIN = np.zeros((1, 3))


def rho(text, T, p=101325.0):
    return compile_state(text, 550e-9).evaluate(ORIGIN, np.array([T]), np.array([p]))[0][0]


def test_every_fill_has_the_species_keys_and_states_a_source():
    for key, e in EOS.items():
        f = e.fill()
        assert set(f) == {"rho", "rho_file", "rho_valid", "rho_source"}, key
        assert f["rho_file"] == "" and f["rho_source"], key
        assert all(r["var"] in ("T", "p") and r["min"] <= r["max"] for r in f["rho_valid"])


def test_ideal_gas_is_pM_over_RT_with_the_catalogue_molar_mass():
    for gas in ("air", "n2", "he"):
        e = EOS[f"ideal_{gas}"]
        M = CATALOGUE[gas].molar_mass
        got = rho(e.rho, 350.0, 2e5)
        print(f"\n[ideal {gas}] rho(350 K, 2 bar) = {got:.6f} kg/m3")
        assert got == pytest.approx(2e5 * M / (R_GAS * 350.0), rel=1e-14)


def test_kell_water_at_20_C_is_the_printed_value():
    got = rho(EOS["kell_water"].rho, 293.15)
    print(f"\n[Kell] rho(20 °C) = {got:.4f} kg/m3, printed 998.2041")
    assert got == pytest.approx(998.2041, abs=2e-4)


def test_linear_expansion_text_round_trips():
    text = linear_expansion(2510.0, 7.1e-6, 293.15)
    assert text == "2510.0*(1 - 3*7.1e-06*(T - 293.15))"
    assert linear_expansion_params(text) == (2510.0, 7.1e-6, 293.15)
    assert rho(text, 313.15) == pytest.approx(2510.0 * (1 - 3 * 7.1e-6 * 20))
    assert linear_expansion_params("2510") is None
    assert linear_in_T("2400 - 0.05*T") and not linear_in_T("2400 - 0.05*T + x")
    assert not linear_in_T("2510") and not linear_in_T("1000/T")


def _with(k_fill: dict, rho_fill: dict) -> SimulationSpec:
    d = load_preset("chromatic_lens").to_dict()
    d["components"][0]["species"][0].update(k_fill | rho_fill)
    return SimulationSpec.from_dict(d)


@pytest.mark.parametrize("key", sorted(EOS))
def test_every_fill_builds_in_a_component(key):
    material = {"kell_water": "water", "constant": "nbk7"}.get(
        key, key.split("_", 1)[1] if "_" in key else "nbk7"
    )
    built = build(_with(CATALOGUE[material].fill(), EOS[key].fill()), line=0)
    assert built.scene.components  # no SpecError
