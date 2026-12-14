"""Scene builders shared by the tests."""

import warnings

import numpy as np

from grinray import Component, GrinRodLens, Scene, ValidityWarning, grid_coordinates


def box_grid(lo, hi, dx):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    shape = tuple(round(v) + 1 for v in (hi - lo) / dx)
    return shape, lo, grid_coordinates(shape, dx, lo)


def scene_with(n_ambient, *components):
    """Scene with components added; face-ramp warnings are silenced."""
    scene = Scene(n_ambient)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ValidityWarning)
        for c in components:
            scene.add(c)
    return scene


def gaussian_bump(center, sigma, dn, half_width, dx, n0=1.0):
    """n0 + dn * exp(-|r - c|^2 / (2 sigma^2)) sampled on a cube of given half-width."""
    c = np.asarray(center, float)
    _shape, lo, x = box_grid(c - half_width, c + half_width, dx)
    n = n0 + dn * np.exp(-((x - c) ** 2).sum(axis=-1) / (2 * sigma**2))
    return Component.from_grid(n, dx, lo, n0, name="bump")


def test_lens(ramp=25e-6, n_ambient=1.0, z_entry=0.0, focal_length=0.05, radius=5e-3):
    return GrinRodLens.from_focal_length(
        focal_length, n0=1.5, radius=radius, length=0.02, z_entry=z_entry, ramp=ramp,
        n_ambient=n_ambient,
    )  # fmt: skip


test_lens.__test__ = False  # not a pytest test despite the name
