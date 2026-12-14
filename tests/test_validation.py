"""The physics and validity tests from the specification (a-c, e-g, i, j).

(d) is in test_medium.py and (h) in test_spline.py. Every test prints its
key numbers; run ``uv run pytest -s`` to see them.
"""

import warnings

import numpy as np
import pytest

from grinray import (
    Component,
    Detector,
    RayBundle,
    RayStatus,
    TraceOptions,
    ValidityFlag,
    ValidityWarning,
    collimated_beam,
    point_source,
    trace,
)
from grinray.medium import smoothstep5
from tests.scenes import box_grid, gaussian_bump, scene_with, test_lens

LAMBDA = 550e-9


def quiet_trace(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ValidityWarning)
        return trace(*args, **kwargs)


def axis_crossing(hits, z_ref):
    """z where each (meridional, straight) exiting ray meets the axis, minus z_ref."""
    rho = np.linalg.norm(hits.positions[:, :2], axis=1)
    drho = (hits.positions[:, :2] * hits.directions[:, :2]).sum(axis=1) / rho
    return hits.positions[:, 2] - rho / drho * hits.directions[:, 2] - z_ref


# --- (a) uniform medium ---------------------------------------------------------


def test_a_uniform_medium_straight_rays_and_opl():
    n = 1.33
    shape, lo, _ = box_grid((-0.01, -0.01, 0.0), (0.01, 0.01, 0.04), 1e-3)
    scene = scene_with(n, Component.from_grid(np.full(shape, n), 1e-3, lo, n))
    rays = point_source((0, 0, -0.01), (0.1, 0, 1), 0.15, 9)
    det = Detector((0, 0, 0.05), (0, 0, 1), 0.1, 0.1, (8, 8))
    res = quiet_trace(scene, rays, det, TraceOptions(wavelength=LAMBDA), checkpoints=[0.01, 0.03])
    hits = res.hits
    start = rays.origins[hits.ray_index]
    dist = np.linalg.norm(hits.positions - start, axis=1)
    rel = np.abs(hits.opl / (n * dist) - 1).max()
    # straightness: checkpoint positions lie on the launch line
    d = rays.directions[hits.ray_index]
    cp = res.checkpoint_positions[:, hits.ray_index]
    off = cp - start - ((cp - start) * d).sum(-1, keepdims=True) * d
    dev = np.linalg.norm(off, axis=-1).max()
    print(f"\n[a] {len(hits)} rays: max |OPL/(n*distance) - 1| = {rel:.2e}; "
          f"max deviation from straight line = {dev:.2e} m")  # fmt: skip
    assert len(hits) == len(rays)
    assert rel < 1e-9
    assert dev < 1e-12


# --- (b) layered medium ----------------------------------------------------------


def test_b_layered_medium_conserves_px_pz():
    n0, grad = 1.5, 3.0  # n(y) = n0 + grad * y
    _shape, lo, x = box_grid((-0.03, -0.03, 0.0), (0.03, 0.03, 0.1), 1e-3)
    field = Component.from_grid(n0 + grad * x[..., 1], 1e-3, lo, n0)
    scene = scene_with(n0, field)
    rays = point_source((0, -0.01, 0.01), (0, 0.2, 1), 0.25, 7)
    det = Detector((0, 0, 0.09), (0, 0, 1), 0.1, 0.1, (8, 8))
    cps = np.linspace(0.02, 0.08, 7)
    res = quiet_trace(scene, rays, det, TraceOptions(wavelength=LAMBDA), checkpoints=cps)
    assert res.count(RayStatus.DETECTED) == len(rays)
    p0 = scene.n(rays.origins)[:, None] * rays.directions
    p_along = np.concatenate([res.checkpoint_momenta, res.momenta[None]], axis=0)
    dpx = np.abs(p_along[..., 0] - p0[:, 0]).max()
    dpz = np.abs(p_along[..., 2] - p0[:, 2]).max()
    bend = np.abs(res.momenta[:, 1] - p0[:, 1]).max()
    print(f"\n[b] n = {n0} + {grad} y: p_y changes by up to {bend:.3e} along the rays, "
          f"max |dp_x| = {dpx:.2e}, max |dp_z| = {dpz:.2e}")  # fmt: skip
    assert bend > 1e-2  # rays really bend
    assert dpx < 1e-9 and dpz < 1e-9


# --- (c) |p| = n(r) ----------------------------------------------------------------


def test_c_momentum_norm_equals_index():
    lens = test_lens(ramp=25e-6)
    bump = gaussian_bump((0, 0, -0.03), 3e-3, 2e-3, 0.01, 0.5e-3)
    scene = scene_with(1.0, bump, lens.component())
    rays = collimated_beam((0, 0, -0.045), (0, 0, 1), 6e-3, n_u=7, aperture="circle")
    det = Detector((0, 0, lens.z_exit + 0.03), (0, 0, 1), 0.02, 0.02, (8, 8))
    res = quiet_trace(scene, rays, det, TraceOptions(wavelength=LAMBDA))
    after = np.abs(np.linalg.norm(res.momenta, axis=1) / scene.n(res.positions) - 1).max()
    print(f"\n[c] max relative drift of |p| from n(r) before correction: "
          f"{res.max_rel_drift.max():.2e}; after correction: {after:.1e}")  # fmt: skip
    assert res.max_rel_drift.max() < 1e-5
    assert after < 1e-14


# --- (e) Snell's law through a smooth ramp ------------------------------------------


@pytest.mark.parametrize("theta1_deg", [10.0, 30.0, 50.0])
def test_e_snell_through_ramp(theta1_deg):
    n1, n2, z0, ramp = 1.0, 1.5, 0.008, 0.004
    dx = 1e-4
    _shape, lo, x = box_grid((-0.012, -0.004, 0.0), (0.012, 0.004, 0.02), dx)
    n = n1 + (n2 - n1) * smoothstep5((x[..., 2] - z0) / ramp)[0]
    scene = scene_with(n1, Component.from_grid(n, dx, lo, n1))
    th = np.deg2rad(theta1_deg)
    rays = RayBundle([[-0.004, 0, 0.004]], [np.sin(th), 0, np.cos(th)], 1.0)
    det = Detector((0, 0, 0.0155), (0, 0, 1), 0.05, 0.05, (4, 4))
    res = quiet_trace(scene, rays, det, TraceOptions(wavelength=LAMBDA))
    d = res.hits.directions[0]
    sin2 = np.hypot(d[0], d[1])
    err = abs(n1 * np.sin(th) - n2 * sin2)
    print(f"\n[e] theta1 = {theta1_deg:4.1f} deg -> theta2 = {np.degrees(np.arcsin(sin2)):.6f} deg; "
          f"|n1 sin(theta1) - n2 sin(theta2)| = {err:.2e}")  # fmt: skip
    assert err < 1e-8


# --- (f) lens focus vs ramp length ------------------------------------------------


def test_f_lens_back_focus_converges_as_ramp_shrinks():
    errors = []
    for ramp in (400e-6, 100e-6, 25e-6, 6.25e-6):
        lens = test_lens(ramp=ramp)
        scene = scene_with(1.0, lens.component())
        heights = np.linspace(0.02, 0.1, 5) * lens.radius  # < 0.1 a
        rays = RayBundle(np.column_stack([heights, 0 * heights, np.full(5, -1e-3)]), [0, 0, 1], 1)
        det = Detector((0, 0, lens.z_exit + 2e-3), (0, 0, 1), 0.02, 0.02, (4, 4))
        res = quiet_trace(scene, rays, det, TraceOptions(wavelength=LAMBDA))
        z = axis_crossing(res.hits, lens.z_exit)
        paraxial = np.polyfit(heights**2, z, 1)[1]  # extrapolate to height -> 0
        expected = 1.0 / (lens.n0 * lens.g * np.tan(lens.g * lens.length))
        errors.append(paraxial - expected)
        print(f"\n[f] l_r = {ramp * 1e6:7.2f} um: crossing {z.min() * 1e3:.6f}..{z.max() * 1e3:.6f} mm "
              f"(heights 0.02a..0.1a), paraxial {paraxial * 1e3:.6f} mm, "
              f"1/(n0 g tan gL) = {expected * 1e3:.6f} mm, error {errors[-1] * 1e6:+.3f} um",
              end="")  # fmt: skip
    errors = np.abs(errors)
    assert np.all(np.diff(errors) < 0), "error must shrink with l_r"
    assert errors[-1] < 1e-6


# --- (g) imaging an on-axis point ----------------------------------------------------


def test_g_point_source_images_at_paraxial_prediction():
    lens = test_lens(ramp=10e-6)
    scene = scene_with(1.0, lens.component())
    z_obj = lens.z_entry - 0.15
    predicted = lens.image_plane_z(z_obj)
    half = 0.1 * lens.radius / (lens.z_entry - z_obj)
    rays = point_source((0, 0, z_obj), (0, 0, 1), half, 11)
    off_axis = np.linalg.norm(rays.directions[:, :2], axis=1) > 0
    rays = RayBundle(rays.origins[off_axis], rays.directions[off_axis], 1.0)
    det = Detector((0, 0, lens.z_exit + 1e-3), (0, 0, 1), 0.02, 0.02, (4, 4))
    res = quiet_trace(scene, rays, det, TraceOptions(wavelength=LAMBDA))
    hits = res.hits
    z = axis_crossing(hits, 0.0)
    angle2 = 1 - (rays.directions[hits.ray_index, 2]) ** 2  # sin^2 of launch angle
    traced = np.polyfit(angle2, z, 1)[1]
    print(
        f"\n[g] object z = {z_obj} m: paraxial image z = {predicted:.7f} m, "
        f"traced (angle -> 0) = {traced:.7f} m, difference {(traced - predicted) * 1e6:+.3f} um"
    )
    assert abs(traced - predicted) < 2e-6


# --- (i) validity flags ----------------------------------------------------------------


def test_i_small_bump_is_flagged_large_bump_is_not():
    opts = TraceOptions(wavelength=LAMBDA, noise_max=1.0)  # only checks a/b matter here
    small = gaussian_bump((0, 0, 0), 5e-6, 0.01, 30e-6, 1e-6)
    beam = collimated_beam((0, 0, -40e-6), (0, 0, 1), 20e-6, n_u=9)
    det = Detector((0, 0, 1e-3), (0, 0, 1), 1e-3, 1e-3, (8, 8))
    with pytest.warns(ValidityWarning):
        r_small = trace(scene_with(1.0, small), beam, det, opts)

    large = gaussian_bump((0, 0, 0), 5e-3, 0.01, 0.015, 0.5e-3)
    beam = collimated_beam((0, 0, -0.02), (0, 0, 1), 0.02, n_u=9)
    det = Detector((0, 0, 0.05), (0, 0, 1), 0.05, 0.05, (8, 8))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ValidityWarning)
        r_large = trace(scene_with(1.0, large), beam, det, opts)

    bad = ValidityFlag.SLOW_VARIATION | ValidityFlag.DIFFRACTION
    n_small = int(np.count_nonzero(r_small.flags & bad))
    n_large = int(np.count_nonzero(r_large.flags & bad))
    print(f"\n[i] 5 um bump: {n_small}/{len(r_small.flags)} rays flagged "
          f"(max eta {r_small.report.max_eta:.2e}, max distance/Fresnel "
          f"{r_small.report.max_fresnel_ratio:.2e}); 5 mm bump: {n_large}/{len(r_large.flags)} "
          f"(max eta {r_large.report.max_eta:.2e}, max distance/Fresnel "
          f"{r_large.report.max_fresnel_ratio:.2e})")  # fmt: skip
    assert n_small > 0
    assert n_large == 0


def test_i_focusing_lens_triggers_crossing_flag():
    lens = test_lens()
    scene = scene_with(1.0, lens.component())
    beam = collimated_beam((0, 0, -1e-3), (0, 0, 1), lens.radius, n_u=9, aperture="circle")
    bfd = lens.back_focal_distance
    cps = [lens.z_exit + 0.5 * bfd, lens.z_exit + 1.5 * bfd]
    det = Detector((0, 0, lens.z_exit + 2 * bfd), (0, 0, 1), 0.02, 0.02, (8, 8))
    with pytest.warns(ValidityWarning, match="crossing"):
        res = trace(scene, beam, det, TraceOptions(wavelength=LAMBDA), checkpoints=cps)
    flagged = int(np.count_nonzero(res.flags & ValidityFlag.RAY_CROSSING))
    print(f"\n[i] focusing lens: {flagged}/{len(beam)} rays flagged for crossing\n    "
          + str(res.crossing).replace("\n", "\n    "))  # fmt: skip
    assert flagged > 0.9 * len(beam)
    region = res.crossing.regions[0]
    assert region.z_from < lens.z_exit + bfd < region.z_to
    n_diff = int(np.count_nonzero(res.flags & ValidityFlag.DIFFRACTION))
    print(f"\n[i] focusing GRIN component: {n_diff}/{len(beam)} rays flagged by check (b)")


# --- (j) convergence ----------------------------------------------------------------------


def test_j_tightening_tolerances_changes_little():
    lens = test_lens(ramp=50e-6, z_entry=0.03)
    bump = gaussian_bump((0, 0, 0), 3e-3, 1e-3, 0.01, 0.5e-3)
    scene = scene_with(1.0, bump, lens.component())
    beam = collimated_beam((0, 0, -0.012), (0, 0, 1), 6e-3, n_u=7, aperture="circle")
    det = Detector((0, 0, lens.z_exit + 0.8 * lens.back_focal_distance), (0, 0, 1),
                   0.02, 0.02, (8, 8))  # fmt: skip
    base = TraceOptions(wavelength=LAMBDA)
    tight = TraceOptions(wavelength=LAMBDA, opl_tol=LAMBDA / 1e5, position_tol=LAMBDA / 1e4,
                         momentum_tol=1e-11)  # fmt: skip
    r0 = quiet_trace(scene, beam, det, base)
    r1 = quiet_trace(scene, beam, det, tight)
    assert np.array_equal(r0.hits.ray_index, r1.hits.ray_index)
    dpos = np.linalg.norm(r0.hits.positions - r1.hits.positions, axis=1).max()
    dopl = np.abs(r0.hits.opl - r1.hits.opl).max()
    print(f"\n[j] default vs 100x tighter tolerances ({r0.n_steps.mean():.0f} vs "
          f"{r1.n_steps.mean():.0f} steps/ray): max hit shift {dpos * 1e9:.3f} nm "
          f"(limit {LAMBDA / 10 * 1e9:.0f} nm), max OPL change {dopl / LAMBDA:.2e} lambda0 "
          f"(limit 1e-2)")  # fmt: skip
    assert dopl < LAMBDA / 100
    assert dpos < LAMBDA / 10


def test_display_planes_record_paths_without_changing_the_verdict():
    lens = test_lens()
    scene = scene_with(1.0, lens.component())
    beam = collimated_beam((0, 0, -1e-3), (0, 0, 1), lens.radius, n_u=5, aperture="circle")
    det = Detector((0, 0, lens.z_exit + 2 * lens.back_focal_distance), (0, 0, 1), 0.02, 0.02,
                   (8, 8))  # fmt: skip
    planes = np.linspace(lens.z_exit + 1e-3, det.center[2] - 1e-3, 40)
    plain = quiet_trace(scene, beam, det, TraceOptions(wavelength=LAMBDA))
    shown = quiet_trace(scene, beam, det, TraceOptions(wavelength=LAMBDA), display_planes=planes)
    assert np.array_equal(plain.flags, shown.flags)
    assert shown.crossing is None and len(shown.checkpoint_z) == 0
    assert shown.display_positions.shape == (40, len(beam), 3)
    assert np.all(np.isfinite(shown.display_positions[:, :, 2]))
    assert np.allclose(shown.display_positions[:, 0, 2], planes)
