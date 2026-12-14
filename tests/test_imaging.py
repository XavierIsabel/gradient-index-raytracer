"""Stops applied after the trace, the reference comparison and the stop check."""

import warnings

import numpy as np
import pytest

from grinray import Component, Detector, ExpressionScalar, RayBundle, RayStatus, TraceOptions, trace
from grinray.expr import compile_transmission
from grinray.imaging import (
    Stop,
    analyze,
    apply_stops,
    crossing_xy,
    segment_planes,
    segments,
    stop_check,
)
from tests.scenes import scene_with, test_lens

LAMBDA = 550e-9


def run(scene, rays, det, planes=None):
    planes = segment_planes(scene) if planes is None else planes
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = trace(scene, rays, det, TraceOptions(wavelength=LAMBDA), display_planes=planes)
    return res, segments(res, rays, segment_planes(scene))


def fan():
    """Rays from x = -4..4 mm, parallel to z, through a GRIN rod focusing them."""
    lens = test_lens()
    h = np.linspace(-4e-3, 4e-3, 9)
    rays = RayBundle(np.column_stack([h, 0 * h, np.full(9, -5e-3)]), [0, 0, 1], 1.0)
    det = Detector(
        (0, 0, lens.z_exit + 2 * lens.back_focal_distance), (0, 0, 1), 0.02, 0.02, (8, 8)
    )
    return lens, scene_with(1.0, lens.component()), rays, det


def test_segment_crossing_matches_dense_display_planes():
    lens, scene, rays, det = fan()
    z_stop = lens.z_exit + 0.6 * lens.back_focal_distance
    res, seg = run(scene, rays, det, planes=sorted(set(segment_planes(scene)) | {z_stop}))
    xy, back = crossing_xy(seg, z_stop)
    k = int(np.flatnonzero(np.isclose(res.display_z, z_stop))[0])
    assert np.allclose(xy, res.display_positions[k][:, :2], atol=1e-12)
    assert not back.any()


def test_stops_block_and_attenuate_and_order_matters():
    lens, scene, rays, det = fan()
    _res, seg = run(scene, rays, det)
    z = lens.z_exit + 0.5 * lens.back_focal_distance
    iris = Stop("iris", np.array([0, 0, z]), compile_transmission("step(0.0015**2 - x**2 - y**2)"))
    half = Stop("filter", np.array([0, 0, z + 1e-3]), compile_transmission("0.5"))
    eff = apply_stops([half, iris], seg)
    xy = crossing_xy(seg, z)[0]
    inside = np.hypot(xy[:, 0], xy[:, 1]) < 0.0015
    assert np.allclose(eff.factor[inside], 0.5) and np.all(eff.factor[~inside] == 0)
    assert np.all(eff.blocked_by[~inside] == 1) and np.all(eff.blocked_by[inside] == -1)


def test_rays_that_never_reach_a_stop_are_untouched():
    _lens, scene, rays, det = fan()
    _res, seg = run(scene, rays, det)
    far = Stop("far", np.array([0, 0, det.center[2] + 0.01]), compile_transmission("0"))
    assert np.all(apply_stops([far], seg).factor == 1)


def test_turned_back_rays_are_excluded_and_counted():
    seg_launch = np.array([[0, 0, 0, 0, 0, 1.0], [0, 0, 0, 0, 0, 1.0]])
    from grinray.imaging import Segments

    states = np.full((2, 1, 6), np.nan)
    states[:, 0] = [[0, 0, 0.01, 0, 0.6, 0.8], [0, 0, 0.01, 0, 0.6, -0.8]]  # second goes back
    seg = Segments(np.array([0.01]), seg_launch, states, np.array([[0, 0, 0.05], [0, 0, 0.05]]),
                   np.array([[0, 0, 1.0], [0, 0, 1.0]]))  # fmt: skip
    xy, back = crossing_xy(seg, 0.02)
    assert np.isfinite(xy[0]).all() and np.isnan(xy[1]).all() and back.tolist() == [False, True]
    assert xy[0, 1] == pytest.approx(0.0075)


def test_stop_check_flags_narrow_slit_not_wide_iris_and_handles_a_point_focus():
    pts = np.random.default_rng(0).uniform(-0.005, 0.005, (500, 2))
    slit = Stop("slit", np.zeros(3), compile_transmission("step(0.000005**2 - x**2)"))
    iris = Stop("iris", np.zeros(3), compile_transmission("step(0.01**2 - x**2 - y**2)"))
    assert stop_check(slit, pts, LAMBDA, 1e-3).flagged
    assert not stop_check(iris, pts, LAMBDA, 1e-3).flagged
    focus = np.zeros((10, 2))
    c = stop_check(iris, focus, LAMBDA, 1e-3)
    assert c.flagged and np.isfinite(c.width)
    assert stop_check(slit, pts, LAMBDA, None).flagged is False  # no reference: report only


def test_analyze_compares_with_the_reference():
    lens, scene, rays, det = fan()
    bump = Component((0, 0, -2.5e-3), (0.012, 0.012, 0.003), 1e-3, 1.0,
                     index=ExpressionScalar("1 + 1e-3*exp(-(x**2 + y**2)/(2*0.002**2))"))  # fmt: skip
    with_obj = scene_with(1.0, bump, lens.component())
    obj = run(with_obj, rays, det)
    ref = run(scene, rays, det, planes=segment_planes(with_obj))
    ref = (ref[0], segments(ref[0], rays, segment_planes(with_obj)))
    stop = Stop("iris", np.array([0, 0, lens.z_exit + 0.01]), compile_transmission("1"))
    im = analyze([stop], det, obj, ref, LAMBDA)
    assert im.displacement.shape == (len(im.displacement_rays), 2)
    assert np.abs(im.displacement).max() > 0
    assert im.reference_image.shape == im.image.shape == (8, 8)
    assert im.image.sum() == pytest.approx(det.image(obj[0].hits).sum())
    assert RayStatus.BLOCKED == 2


def test_rays_travelling_backwards_are_counted_on_a_real_trace():
    lens, scene, rays, det = fan()
    back = RayBundle(np.vstack([rays.origins, [[0, 0, 0.001]]]),
                     np.vstack([rays.directions, [[0, 0, -1.0]]]), 1.0)  # fmt: skip
    _res, seg = run(scene, back, det)
    stop = Stop("s", np.array([0, 0, lens.z_exit + 0.01]), compile_transmission("1"))
    assert apply_stops([stop], seg).turned_back == 1


def test_run_images_are_tube_images_and_uniform_for_a_uniform_beam():
    from grinray.runner import run
    from grinray.spec import DetectorSpec, SimulationSpec, SourceSpec

    s = SimulationSpec(components=[], source=SourceSpec(kind="collimated", center=[0, 0, 0],
                       width=0.025, height=0.025, n_u=10, n_v=10),
                       detector=DetectorSpec(center=[0, 0, 0.05], width=0.03, height=0.03,
                                             pixels=[64, 64]))  # fmt: skip
    im = run(s).first.imaging
    assert im.image_model == "ray tubes"
    inside = im.image[16:48, 16:48]  # well inside the 25 mm beam on a 30 mm sensor
    assert np.allclose(inside, inside.mean(), rtol=1e-9)
    assert im.image.sum() == pytest.approx(1.0, rel=1e-12)


def test_a_line_of_rays_falls_back_to_hits():  # Review Focus 3
    from grinray.runner import run
    from grinray.spec import load_preset

    im = run(load_preset("ray_bending_bump")).first.imaging
    assert im.image_model.startswith("ray hits") and "line" in im.image_model


def test_all_rays_blocked_gives_a_zero_image():  # Review Focus 5
    from grinray.runner import run
    from grinray.spec import StopSpec, load_preset

    s = load_preset("grin_lens_focus")
    s.stops = [StopSpec(name="wall", center=[0, 0, 0.03], transmission="0")]
    im = run(s).first.imaging
    assert np.isfinite(im.image).all() and im.image.sum() == 0


def test_tube_image_has_the_same_orientation_as_the_hit_histogram():
    from grinray.runner import run
    from grinray.spec import DetectorSpec, SimulationSpec, SourceSpec

    s = SimulationSpec(components=[], source=SourceSpec(kind="collimated", center=[0.004, -0.006, 0],
                       width=0.002, height=0.002, n_u=1 + 1, n_v=2),
                       detector=DetectorSpec(center=[0, 0, 0.05], width=0.02, height=0.02,
                                             pixels=[10, 10]))  # fmt: skip
    ln = run(s).first
    hits = ln.built.detector.image(ln.result.hits)
    tube = ln.imaging.image
    assert ln.imaging.image_model == "ray tubes"
    assert np.unravel_index(tube.argmax(), tube.shape) in {
        np.unravel_index(i, hits.shape) for i in np.flatnonzero(hits)}  # fmt: skip


def _bump_spec(n_expr: str, n_u: int = 10):
    """A 16 mm square beam of n_u x n_u rays through a Gaussian bump onto a 25 mm sensor."""
    from grinray.spec import ComponentSpec, DetectorSpec, RangeSpec, SimulationSpec, SourceSpec

    return SimulationSpec(
        components=[ComponentSpec(name="bump", center=[0, 0, 0.02], size=[0.024, 0.024, 0.04],
                                  ramp=0.002, mode="index", n=n_expr, under_test=True,
                                  n_valid=[RangeSpec("lam", 1e-8, 1e-3), RangeSpec("T", 0, 1e4)])],
        source=SourceSpec(kind="collimated", center=[0, 0, -0.005], width=0.016, height=0.016,
                          n_u=n_u, n_v=n_u),
        detector=DetectorSpec(center=[0, 0, 0.06], width=0.025, height=0.025, pixels=[64, 64]),
    )  # fmt: skip


GAUSS = "exp(-(x**2 + y**2 + z**2)/(2*0.004**2))"


def test_lost_light_is_flagged():
    from grinray.runner import run

    im = run(_bump_spec(f"1 + 0.5*{GAUSS}")).first.imaging
    st = im.tube_stats
    lost = st.power_dropped / (st.power_in + st.power_dropped)
    assert lost > 0.1
    assert any("of the light is in tubes with a ray that missed the sensor" in p
               for p in im.problems)  # fmt: skip
    weak = run(_bump_spec(f"1 + 0.0001*{GAUSS}")).first.imaging
    assert not any("missed the sensor" in p for p in weak.problems)


def test_too_few_tubes_is_flagged():
    from grinray.runner import run

    coarse = run(_bump_spec(f"1 + 0.0001*{GAUSS}", n_u=2)).first.imaging
    assert coarse.tube_stats.deposited == 4
    assert "sensor image: made of only 4 ray tubes; use more rays" in coarse.problems
    fine = run(_bump_spec(f"1 + 0.0001*{GAUSS}", n_u=10)).first.imaging
    assert not any("ray tubes; use more rays" in p for p in fine.problems)
