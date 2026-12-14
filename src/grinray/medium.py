"""Material relations: refractive index from density (Lorentz-Lorenz), ideal gas.

Lorentz-Lorenz with the *specific refraction* K (m^3/kg) of a material at the
wavelength of the line being traced:

    (n^2 - 1) / (n^2 + 2) = K * rho      =>      n = sqrt((1 + 2 K rho) / (1 - K rho))

For a mixture the refractions add: K*rho -> sum_i K_i * rho_i, with rho_i the
partial density of component i.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numpy.typing import ArrayLike

GAS_CONSTANT = 8.314462618  # J/(mol K)
STANDARD_PRESSURE = 101325.0  # Pa, one standard atmosphere
ROOM_TEMPERATURE = 293.15  # K (20 °C), the usual reference temperature of optical data


def specific_refraction(n_ref: float, rho_ref: float) -> float:
    """Specific refraction K (m^3/kg) from one reference point (n_ref, rho_ref)."""
    if rho_ref <= 0:
        raise ValueError(f"reference density must be positive, got {rho_ref}")
    if n_ref <= 0:
        raise ValueError(f"reference index must be positive, got {n_ref}")
    n2 = n_ref * n_ref
    return (n2 - 1.0) / ((n2 + 2.0) * rho_ref)


def index_from_k_rho(k_rho: ArrayLike) -> np.ndarray:
    """Refractive index from the dimensionless product K*rho (or sum K_i*rho_i)."""
    k_rho = np.asarray(k_rho, dtype=float)
    if not np.all(np.isfinite(k_rho)):
        raise ValueError("K*rho contains NaN or inf")
    if np.any(k_rho >= 1.0):
        raise ValueError(
            f"K*rho >= 1 (max {k_rho.max():.6g}): Lorentz-Lorenz index is undefined there"
        )
    if np.any(k_rho <= -0.5):
        raise ValueError(f"K*rho <= -0.5 (min {k_rho.min():.6g}) gives n^2 <= 0")
    return np.sqrt((1.0 + 2.0 * k_rho) / (1.0 - k_rho))


def index_from_density(rho: ArrayLike, k: float) -> np.ndarray:
    """Refractive index of a single material with density ``rho``."""
    return index_from_densities([(rho, k)])


def index_from_densities(components: Iterable[tuple[ArrayLike, float]]) -> np.ndarray:
    """Refractive index of a mixture given ``(rho_i, K_i)`` pairs."""
    k_rho = None
    for rho, k in components:
        rho = np.asarray(rho, dtype=float)
        if np.any(rho < 0):
            raise ValueError("density must be non-negative")
        term = k * rho
        k_rho = term if k_rho is None else k_rho + term
    if k_rho is None:
        raise ValueError("at least one (rho, K) component is required")
    return index_from_k_rho(k_rho)


def ideal_gas_density(pressure: ArrayLike, temperature: ArrayLike, molar_mass: float) -> np.ndarray:
    """rho = P M / (R T), in kg/m^3."""
    return (
        np.asarray(pressure, float) * molar_mass / (GAS_CONSTANT * np.asarray(temperature, float))
    )


def grid_coordinates(
    shape: tuple[int, int, int], spacing: ArrayLike, origin: ArrayLike = (0, 0, 0)
) -> np.ndarray:
    """Node coordinates of a regular grid, shape (Nx, Ny, Nz, 3)."""
    spacing = np.broadcast_to(np.asarray(spacing, dtype=float), (3,))
    origin = np.broadcast_to(np.asarray(origin, dtype=float), (3,))
    axes = [origin[a] + spacing[a] * np.arange(shape[a]) for a in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)


def smoothstep5(t: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """C2 step S(t) = 6t^5 - 15t^4 + 10t^3 on [0, 1] (clamped), with S' and S''."""
    t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
    t2 = t * t
    s = t2 * t * (10.0 + t * (-15.0 + 6.0 * t))
    ds = 30.0 * t2 * (1.0 - t) ** 2
    d2s = 60.0 * t * (1.0 - t) * (1.0 - 2.0 * t)
    return s, ds, d2s
