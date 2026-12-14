import numpy as np
import pytest

from grinray import (
    Component,
    Scene,
    ideal_gas_density,
    index_from_densities,
    index_from_density,
    index_from_k_rho,
    specific_refraction,
)
from tests.scenes import box_grid, test_lens


def test_specific_refraction_round_trip():
    k = specific_refraction(1.5, 2500.0)
    assert index_from_density(2500.0, k) == pytest.approx(1.5, rel=1e-14)


def test_k_rho_at_or_above_one_raises():
    with pytest.raises(ValueError, match="K\\*rho >= 1"):
        index_from_k_rho(1.0)
    with pytest.raises(ValueError):
        index_from_density([100.0, 2000.0], 1e-3)


def test_negative_density_raises():
    with pytest.raises(ValueError):
        index_from_density(-1.0, 1e-4)


def test_mixture_adds_k_rho():
    k1, k2 = 2e-4, 1.5e-4
    rho1, rho2 = np.array([100.0, 300.0]), np.array([50.0, 10.0])
    mix = index_from_densities([(rho1, k1), (rho2, k2)])
    assert np.allclose(mix, index_from_k_rho(k1 * rho1 + k2 * rho2), rtol=1e-15)


def test_ideal_gas_density_of_air():
    assert ideal_gas_density(101325.0, 300.0, 0.029) == pytest.approx(1.178, abs=1e-3)


def test_lorentz_lorenz_water_to_ice():
    """Spec test (d): K from water, predict ice."""
    k_water = specific_refraction(1.333, 998.0)
    n_ice = float(index_from_density(917.0, k_water))
    print(f"\n[d] K(water) = {k_water:.6e} m^3/kg -> n(ice, 917 kg/m^3) = {n_ice:.5f}")
    assert n_ice == pytest.approx(1.30, abs=0.01)


def test_overlap_is_rejected():
    shape, lo, _ = box_grid((-0.01,) * 3, (0.01,) * 3, 1e-3)
    scene = Scene(1.0)
    scene.add(Component.from_grid(np.ones(shape), 1e-3, lo, 1.0))
    with pytest.raises(ValueError, match="overlap"):
        scene.add(Component.from_grid(np.ones(shape), 1e-3, lo + 0.005, 1.0))
    with pytest.raises(ValueError, match="overlap"):
        scene.add(test_lens(z_entry=0.0).component())
