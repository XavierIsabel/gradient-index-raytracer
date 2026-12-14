"""Every experiment the app runs, in one place (cached).

Each function returns ``(scene, rays, result, warnings)`` or a dict of those,
where ``result.workflow`` is the simulator's own description of what it did.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import streamlit as st
from common import LAMBDA, add_quietly, run_trace

from grinray import (
    Component,
    Detector,
    GrinRodLens,
    RayBundle,
    Scene,
    TraceOptions,
    collimated_beam,
    grid_coordinates,
    point_source,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import hot_air_plume as plume_example

OPTS = TraceOptions(wavelength=LAMBDA)


# --- 1. rays bending in a bump / dip / gradient -------------------------------------

DEMO_LO = np.array([-0.012, -0.012, 0.0])
DEMO_HI = np.array([0.012, 0.012, 0.04])
DEMO_DX = 0.5e-3
DEMO_KINDS = [
    "Gaussian bump (higher n in the middle)",
    "Gaussian dip (lower n, like hot air)",
    "Linear gradient across the beam",
    "Uniform",
]


@st.cache_data(show_spinner="Tracing rays…")
def ray_demo(kind: str, dn: float, sigma: float, n_rays: int):
    shape = tuple(round(v) + 1 for v in (DEMO_HI - DEMO_LO) / DEMO_DX)
    x = grid_coordinates(shape, DEMO_DX, DEMO_LO)
    r2 = x[..., 0] ** 2 + x[..., 1] ** 2 + (x[..., 2] - 0.02) ** 2
    if kind == DEMO_KINDS[0]:
        n = 1.0 + dn * np.exp(-r2 / (2 * sigma**2))
    elif kind == DEMO_KINDS[1]:
        n = 1.0 - dn * np.exp(-r2 / (2 * sigma**2))
    elif kind == DEMO_KINDS[2]:
        n = 1.0 + dn * x[..., 0] / 0.01  # dn per cm across x
    else:
        n = np.ones(shape)
    scene = Scene(1.0)
    notes = add_quietly(scene, Component.from_grid(n, DEMO_DX, DEMO_LO, 1.0, name="demo field"))
    rays = collimated_beam((0, 0, -0.005), (0, 0, 1), width=0.016, height=0.0,
                           n_u=n_rays, n_v=1, up=(1, 0, 0))  # fmt: skip
    det = Detector((0, 0, 0.06), (0, 0, 1), 0.05, 0.05, (10, 10), u_axis=(1, 0, 0),
                   placement="fixed at z = 60 mm")  # fmt: skip
    cps = np.arange(-0.004, 0.0595, 0.001)
    result, warns = run_trace(scene, rays, det, OPTS, cps)
    return scene, rays, result, notes + warns


# --- 2. GRIN lens -------------------------------------------------------------------


def make_lens(ramp: float, focal_length: float = 0.05, radius: float = 5e-3) -> GrinRodLens:
    return GrinRodLens.from_focal_length(
        focal_length, n0=1.5, radius=radius, length=0.02, z_entry=0.0, ramp=ramp, n_ambient=1.0
    )


@st.cache_data(show_spinner="Tracing through the lens…")
def lens_focus(ramp: float, n_rays: int, max_height: float):
    """A fan of parallel rays at heights 0..max_height*a in the x-z plane."""
    lens = make_lens(ramp)
    scene = Scene(1.0)
    scene.add(lens.component())
    heights = np.linspace(-max_height, max_height, n_rays) * lens.radius
    rays = RayBundle(np.column_stack([heights, 0 * heights, np.full(n_rays, -2e-3)]),
                     [0, 0, 1], 1.0 / n_rays)  # fmt: skip
    z_end = lens.z_exit + 2 * lens.back_focal_distance
    det = Detector((0, 0, z_end), (0, 0, 1), 0.03, 0.03, (32, 32),
                   placement="twice the back focal distance behind the lens")  # fmt: skip
    cps = np.linspace(-1.9e-3, z_end - 1e-4, 240)
    result, warns = run_trace(scene, rays, det, OPTS, cps)
    return scene, rays, result, warns


@st.cache_data(show_spinner="Tracing a 2D beam through the lens…")
def lens_beam(ramp: float = 25e-6, n_planes: int = 60):
    """A 9x9 beam for the crossing check, sampled on many planes."""
    lens = make_lens(ramp)
    scene = Scene(1.0)
    scene.add(lens.component())
    beam = collimated_beam((0, 0, -1e-3), (0, 0, 1), lens.radius, n_u=9, aperture="circle")
    bfd = lens.back_focal_distance
    cps = np.linspace(lens.z_exit + 0.05 * bfd, lens.z_exit + 1.9 * bfd, n_planes)
    det = Detector((0, 0, lens.z_exit + 2 * bfd), (0, 0, 1), 0.02, 0.02, (16, 16),
                   placement="twice the back focal distance behind the lens")  # fmt: skip
    result, warns = run_trace(scene, beam, det, OPTS, cps)
    return scene, beam, result, warns


@st.cache_data(show_spinner="Imaging a point…")
def point_imaging(object_distance: float, ramp: float):
    lens = make_lens(ramp)
    scene = Scene(1.0)
    scene.add(lens.component())
    z_obj = lens.z_entry - object_distance
    half = np.arctan(0.8 * lens.radius / object_distance)
    rays = point_source((0, 0, z_obj), (0, 0, 1), half, 11)
    det = Detector.at_image_of(lens, z_obj, 0.01, 0.01, (40, 40), u_axis=(1, 0, 0))
    cps = np.linspace(z_obj + 1e-4, det.center[2] - 1e-4, 200)
    result, warns = run_trace(scene, rays, det, OPTS, cps)
    return scene, rays, result, warns, lens, z_obj


# --- 3. validity demos ------------------------------------------------------------------


@st.cache_data(show_spinner="Tracing through the bump…")
def bump(sigma: float, dn: float, distance: float):
    """Gaussian bump of width sigma; sensor `distance` behind its centre."""
    dx = sigma / 5
    half = 6 * sigma
    lo = np.full(3, -half)
    shape = (61, 61, 61)
    x = grid_coordinates(shape, dx, lo)
    n = 1.0 + dn * np.exp(-(x**2).sum(axis=-1) / (2 * sigma**2))
    scene = Scene(1.0)
    notes = add_quietly(scene, Component.from_grid(n, dx, lo, 1.0, name="bump"))
    beam = collimated_beam((0, 0, -half - sigma), (0, 0, 1), 4 * sigma, n_u=9)
    det = Detector((0, 0, distance), (0, 0, 1), 10 * sigma + 2 * distance * 1e-2,
                   10 * sigma + 2 * distance * 1e-2, (16, 16),
                   placement=f"{distance:g} m behind the bump centre")  # fmt: skip
    result, warns = run_trace(scene, beam, det, TraceOptions(wavelength=LAMBDA, noise_max=1.0))
    return scene, beam, result, notes + warns


@st.cache_data(show_spinner="Tracing…")
def noise_demo(n_side: int, pixels: int):
    scene = Scene(1.0)
    beam = collimated_beam((0, 0, 0), (0, 0, 1), 0.01, n_u=n_side, aperture="circle")
    det = Detector((0, 0, 0.01), (0, 0, 1), 0.012, 0.012, (pixels, pixels),
                   placement="1 cm after the source")  # fmt: skip
    result, warns = run_trace(scene, beam, det, OPTS)
    return scene, beam, result, warns


# --- 4. the plume example -----------------------------------------------------------------

PLUME_CHECKPOINTS = [0.0, 0.06, 0.12, 0.18, 0.24]


@st.cache_resource(show_spinner="Building the plume scene…")
def plume_scene():
    scene, lens = plume_example.build_scene()
    empty = Scene(plume_example.N_AMBIENT)
    empty.add(lens.component())
    return scene, empty, lens


@st.cache_data(show_spinner="Tracing the plume experiment (this takes a while)…")
def plume_run(n_dots: int, focus: str, with_plume: bool, pixels: int):
    """One trace of the plume experiment. focus: 'background' or 'plume'."""
    scene, empty, lens = plume_scene()
    rays, pattern = plume_example.build_background(lens, n_dots=n_dots)
    if focus == "background":
        det = plume_example.sensor_for(
            lens, plume_example.Z_BACKGROUND, plume_example.BACKGROUND_WIDTH, pixels
        )
    else:
        det = plume_example.sensor_for(lens, 0.0, plume_example.CUBE, pixels)
    result, warns = run_trace(scene if with_plume else empty, rays, det, OPTS, PLUME_CHECKPOINTS)
    return rays, pattern, det, result, warns


# --- registry for the workflow page -------------------------------------------------------

EXPERIMENTS = {
    "Ray bending demo (Gaussian dip)": lambda: ray_demo(DEMO_KINDS[1], 1e-2, 4e-3, 15),
    "GRIN lens: parallel rays to a focus": lambda: lens_focus(25e-6, 15, 0.8),
    "GRIN lens: imaging a point": lambda: point_imaging(0.15, 25e-6)[:4],
    "Diffraction check: 5 µm bump (flagged)": lambda: bump(5e-6, 0.01, 1e-3),
    "Diffraction check: 5 mm bump (fine)": lambda: bump(5e-3, 0.01, 0.05),
    "Plume, focused on the background (small run)": lambda: _plume_as_tuple("background"),
    "Plume, focused on the plume (small run)": lambda: _plume_as_tuple("plume"),
}


def _plume_as_tuple(focus: str):
    rays, _, _, result, warns = plume_run(16, focus, True, 48)
    return plume_scene()[0], rays, result, warns


@st.cache_data(show_spinner="Measuring how much the plume bends light…")
def plume_deflection(n_rays: int = 91):
    """A line of parallel rays through the plume centre (y = 0), stopped just behind it."""
    scene, _, _ = plume_scene()
    x = np.linspace(-0.045, 0.045, n_rays)
    rays = RayBundle(np.column_stack([x, 0 * x, np.full(n_rays, -0.055)]), [0, 0, 1], 1.0)
    det = Detector((0, 0, 0.055), (0, 0, 1), 0.12, 0.12, (8, 8),
                   placement="just behind the plume box")  # fmt: skip
    result, warns = run_trace(scene, rays, det, TraceOptions(wavelength=LAMBDA, noise_max=1.0))
    return rays, result, warns


def per_point_displacement(rays, hits_a, hits_b):
    """Mean sensor position of each background point's rays, run a vs run b.

    Only rays detected in both runs count. Returns (point index (K, 2), shift (K, 2) in m).
    """
    m = len(rays)
    uv_a = np.full((m, 2), np.nan)
    uv_b = np.full((m, 2), np.nan)
    uv_a[hits_a.ray_index] = hits_a.uv
    uv_b[hits_b.ray_index] = hits_b.uv
    both = np.all(np.isfinite(uv_a), axis=1) & np.all(np.isfinite(uv_b), axis=1)
    pts = rays.grid_index[both, :2]
    keys, inverse = np.unique(pts, axis=0, return_inverse=True)
    shift = np.zeros((len(keys), 2))
    count = np.zeros(len(keys))
    np.add.at(shift, inverse.ravel(), uv_a[both] - uv_b[both])
    np.add.at(count, inverse.ravel(), 1)
    return keys, shift / count[:, None]
