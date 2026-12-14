"""Sharp surfaces: Snell's law, total internal reflection, thin plates, a thick lens."""

import warnings

import numpy as np
import pytest

from grinray import Component, Detector, ExpressionScalar, RayBundle, Scene, TraceOptions, trace

LAMBDA = 550e-9


def run(components, origins, directions, det_z, n_amb=1.0):
    scene = Scene(n_amb)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for c in components:
            scene.add(c)
        rays = RayBundle(np.atleast_2d(origins), np.atleast_2d(directions), 1.0)
        det = Detector((0, 0, det_z), (0, 0, 1), 1.0, 1.0, (4, 4))
        return trace(scene, rays, det, TraceOptions(wavelength=LAMBDA), warn=False)


def glass(n="1.5", center=(0, 0, 0.01), size=(0.02, 0.02, 0.01), surfaces=(), ramp=1e-5):
    return Component(center, size, ramp, 1.0, index=ExpressionScalar(n), surfaces=list(surfaces),
                     sharp=True, name="glass")  # fmt: skip


@pytest.mark.parametrize("theta_deg", [10.0, 35.0, 60.0])
def test_snell_at_a_tilted_plane(theta_deg):
    a = np.deg2rad(20)  # the entry surface is tilted by 20° about y
    tilt = f"z*{float(np.cos(a))!r} - x*{float(np.sin(a))!r}"  # > 0 behind the tilted plane through the centre
    comp = glass(center=(0, 0, 0.02), size=(0.4, 0.4, 0.02), surfaces=[tilt])
    th = np.deg2rad(theta_deg)
    normal = np.array([-np.sin(a), 0, np.cos(a)])
    d = np.array([np.sin(th - a), 0, np.cos(th - a)])  # angle th to the surface normal
    origin = np.array([0, 0, 0.02]) - 0.015 * d  # meets the tilted plane at the box centre
    res = run([comp], origin, d, 0.0205)
    out = res.hits.directions[0]
    sin1 = np.linalg.norm(np.cross(d, normal))
    sin2 = np.linalg.norm(np.cross(out, normal))
    print(f"\n[snell] {theta_deg:4.1f}°: |1.0 sin θ1 − 1.5 sin θ2| = {abs(sin1 - 1.5 * sin2):.2e}")
    assert abs(sin1 - 1.5 * sin2) < 1e-10


def test_total_internal_reflection():
    """Inside glass, a ray meets the top face at 50° (> critical 41.8°): reflected, it then
    leaves through the side face at 40° going down. Refracted instead, it would go up."""
    comp = glass(center=(0, 0, 0.0), size=(0.02, 0.02, 0.02))
    d = np.array([np.sin(np.deg2rad(50)), 0, np.cos(np.deg2rad(50))])
    res = run([comp], [-0.009, 0.0, 0.0], d, 0.2)
    out = res.directions[0]
    assert out[0] > 0 and out[2] < 0
    sin_out = abs(out[2])  # leaving the +x face (normal x) from 40° incidence
    assert sin_out == pytest.approx(1.5 * np.sin(np.deg2rad(40)), rel=1e-9)


def test_thin_plate_shifts_a_ray_sideways():
    t, n, th = 2e-4, 1.5, np.deg2rad(40)
    comp = glass(n=str(n), center=(0, 0, 0.01), size=(0.02, 0.02, t), ramp=1e-6)
    d = np.array([np.sin(th), 0, np.cos(th)])
    res = run([comp], [0.0, 0.0, 0.0], d, 0.02)
    straight = 0.02 * np.tan(th)
    shift = (straight - res.hits.positions[0, 0]) * np.cos(th)
    expected = t * np.sin(th) * (1 - np.cos(th) / np.sqrt(n**2 - np.sin(th) ** 2))
    print(f"\n[plate] lateral shift {shift * 1e6:.4f} µm, expected {expected * 1e6:.4f} µm")
    assert shift == pytest.approx(expected, abs=LAMBDA / 100)  # the position tolerance
    assert np.allclose(res.hits.directions[0], d, atol=1e-12)


def test_biconvex_lens_focuses_at_the_thick_lens_back_focal_distance():
    n, r1, r2, t, a = 1.5, 0.05, 0.05, 0.004, 0.006  # radii, centre thickness, aperture
    front = f"-{t / 2} + {r1} - sqrt({r1}**2 - x**2 - y**2)"
    back = f"{t / 2} - ({r2} - sqrt({r2}**2 - x**2 - y**2))"
    comp = glass(n=str(n), center=(0, 0, 0.0), size=(2 * a, 2 * a, t),
                 surfaces=[f"z - ({front})", f"({back}) - z"])  # fmt: skip
    h = np.linspace(0.1, 0.5, 5) * 1e-3
    origins = np.column_stack([h, 0 * h, np.full(5, -0.01)])
    res = run([comp], origins, [0, 0, 1], 0.03)
    p, d = res.hits.positions, res.hits.directions
    z_cross = p[:, 2] - p[:, 0] * d[:, 2] / d[:, 0]  # where each ray meets the axis
    bfd_traced = np.polyfit(h**2, z_cross, 1)[1] - t / 2
    f = 1 / ((n - 1) * (1 / r1 + 1 / r2 - (n - 1) * t / (n * r1 * r2)))
    bfd = f * (1 - (n - 1) * t / (n * r1))
    print(
        f"\n[lens] back focal distance: traced {bfd_traced * 1e3:.5f} mm, thick-lens {bfd * 1e3:.5f} mm"
    )
    assert bfd_traced == pytest.approx(bfd, rel=1e-5)


def plate_shift(t, n, th):
    return t * np.sin(th) * (1 - np.cos(th) / np.sqrt(n**2 - np.sin(th) ** 2))


@pytest.mark.parametrize("n", [
    1.01,
    1.001,
])  # fmt: skip
def test_small_index_steps_refract_every_ray(n):
    """Gas-like index steps: every one of 25 rays must shift like the textbook plate."""
    t, th = 0.004, np.deg2rad(40)
    comp = glass(n=str(n), center=(0, 0, 0.01), size=(0.1, 0.1, t), ramp=1e-5)
    d = np.array([np.sin(th), 0, np.cos(th)])
    x0 = np.linspace(-0.004, 0.004, 25)
    res = run([comp], np.column_stack([x0, 0 * x0, 0 * x0]), d, 0.02)
    straight = x0 + 0.02 * np.tan(th)
    shift = (straight - res.hits.positions[:, 0]) * np.cos(th)
    assert np.allclose(shift, plate_shift(t, n, th), atol=LAMBDA / 100)


@pytest.mark.parametrize("n", ["1.5", "1.01", "1.001"])
def test_a_step_cut_at_a_sharp_surface_is_accepted(n):
    """A cut step ends just before the surface, so none of its stages sees the jump in n and
    the error control accepts it (it used to reject ~10 steps per crossing, then land a hair
    past the surface with the far side's n)."""
    th = np.deg2rad(40)
    d = np.array([np.sin(th), 0, np.cos(th)])
    res = run([glass(n=n, center=(0, 0, 0.01), size=(0.1, 0.1, 0.004))], [0.0, 0.0, 0.0], d, 0.02)
    print(f"\n[cut] n = {n}: {res.n_rejected[0]} rejected steps for two crossings")
    assert res.n_rejected[0] <= 2


def test_rays_starting_within_the_cut_margin_of_a_surface_do_not_stall():
    """A step cut to length 0 (the ray starts closer to the surface than the cut margin) must
    not leave the next step at length 0: such rays used to run until MAX_ITERATIONS."""
    comp = glass(center=(0, 0, 0.01), size=(0.1, 0.1, 0.004))
    near = [0.008 - 1e-12, 0.008 - 3e-12]  # launched just before the front face
    res = run([comp], [[0.0, 0.0, z] for z in near], [0, 0, 1], 0.02)
    assert np.all(res.status == 1)
    rng = np.random.default_rng(0)  # 1 of these 300 rays ended a step just before the back face
    th = rng.uniform(0, np.deg2rad(50), 300)
    d = np.column_stack([np.sin(th), 0 * th, np.cos(th)])
    o = np.column_stack([rng.uniform(-1e-3, 1e-3, 300), 0 * th, 0 * th])
    res = run([comp], o, d, 0.02)
    assert np.all(res.status == 1)
    assert res.n_steps.max() < 200


def test_cemented_doublet_refracts_at_the_shared_face():
    t, th = 0.002, np.deg2rad(30)
    a = glass(n="1.5", center=(0, 0, 0.001), size=(0.05, 0.05, t))
    b = glass(n="1.7", center=(0, 0, 0.003), size=(0.05, 0.05, t))
    d = np.array([np.sin(th), 0, np.cos(th)])
    res = run([a, b], [0.0, 0.0, -0.001], d, 0.01)
    assert res.status[0] == 1
    assert np.allclose(res.hits.directions[0], d, atol=1e-12)
    straight = 0.011 * np.tan(th)
    shift = (straight - res.hits.positions[0, 0]) * np.cos(th)
    assert shift == pytest.approx(
        plate_shift(t, 1.5, th) + plate_shift(t, 1.7, th), abs=LAMBDA / 100
    )


def test_smooth_cylinder_is_finite_on_its_axis():
    comp = Component((0, 0, 0.01), (0.01, 0.01, 0.01), 5e-4, 1.0, index=ExpressionScalar("1.01"),
                     surfaces=["0.004**2 - x**2 - y**2"], name="rod")  # fmt: skip
    n, g, h = comp.evaluate(np.array([[0.0, 0.0, 0.01]]), hessian=True)
    assert np.all(np.isfinite(g)) and np.all(np.isfinite(h)) and n[0] == pytest.approx(1.01)
    res = run([comp], [0.0, 0.0, 0.0], [0, 0, 1], 0.02)
    assert res.status[0] == 1
