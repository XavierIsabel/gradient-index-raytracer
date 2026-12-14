"""Check (f): image detail finer than the diffraction limit at the sensor."""

import numpy as np
import pytest

from grinray import Detector, RayBundle, Scene, TraceOptions, trace
from grinray.imaging import analyze, diffraction_limit, segments
from grinray.runner import run
from grinray.spec import load_preset, preset_names
from grinray.validity import ValidityFlag

LAM = 550e-9
N = 20  # rays per side (even: no ray on x = 0)


def grid(theta=0.08, z0=-0.05):
    a = abs(z0) * np.tan(theta)
    g = np.linspace(-a, a, N)
    X, Y = np.meshgrid(g, g, indexing="ij")
    iu, iv = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    o = np.column_stack([X.ravel(), Y.ravel(), np.full(N * N, z0)])
    return o, np.column_stack([iu.ravel(), iv.ravel()])


def aimed(foci_x, theta=0.08):
    """Rays from a square pupil at z = -50 mm aimed at (fx, 0, 0): the x < 0 half at
    foci_x[0], the x > 0 half at foci_x[-1]."""
    o, gi = grid(theta)
    fx = np.where(o[:, 0] < 0, foci_x[0], foci_x[-1])
    d = np.column_stack([fx, np.zeros(len(o)), np.zeros(len(o))]) - o
    return RayBundle(o, d, 1.0, gi, quad_axes=(0, 1))


def sensor(z=0.0):
    return Detector((0, 0, z), (0, 0, 1), 1e-3, 1e-3, (8, 8))


def check(bundle, z=0.0):
    det = sensor(z)
    res = trace(Scene(1.0), bundle, det, TraceOptions(wavelength=LAM), warn=False)
    return diffraction_limit(res, bundle, det, LAM, 1.0)


def airy(directions):
    m = directions.mean(axis=0)
    m /= np.linalg.norm(m)
    return 0.61 * LAM / np.sin(np.arccos(np.clip(directions @ m, -1, 1)).max())


def test_a_perfect_focus_is_below_the_diffraction_limit():
    b = aimed([0.0])
    dl = check(b)
    r = airy(b.directions)
    print(f"\nr_A = {r * 1e6:.3f} um, spot {dl.spot_rms[0] * 1e6:.3g} um")
    assert dl.n_imaging == 1 and dl.r_airy[0] == pytest.approx(r, rel=1e-9)
    assert len(dl.below) == 1
    (text,) = dl.problems
    assert text.startswith("(f) sensor diffraction limit:") and f"{r * 1e6:.3g} µm" in text


def test_a_defocused_spot_is_not_flagged():
    dl = check(aimed([0.0]), z=-0.002)
    assert dl.n_imaging == 1 and dl.problems == []


def test_parallel_and_diverging_beams_are_not_imaging():
    o, gi = grid()
    parallel = RayBundle(o, np.tile([0.0, 0.0, 1.0], (len(o), 1)), 1.0, gi, quad_axes=(0, 1))
    point = np.tile([0.0, 0.0, -0.05], (len(o), 1))
    spread = RayBundle(point, o * [1, 1, 0] + [0, 0, 0.05], 1.0, gi, quad_axes=(0, 1))
    for b in (parallel, spread):
        dl = check(b)
        assert dl.n_imaging == 0 and dl.problems == []


def test_small_families_and_bundles_without_a_grid():
    b = aimed([0.0])
    gi = np.column_stack([b.grid_index, np.zeros(len(b), np.intp)])
    gi[:2, 2] = 1  # a second family of 2 rays
    two = RayBundle(b.origins, b.directions, 1.0, gi, quad_axes=(0, 1))
    assert check(two).n_imaging == 1
    nogrid = RayBundle(b.origins, b.directions, 1.0)
    assert check(nogrid).n_imaging == 1


def test_zero_weights_fall_back_to_equal_weights():
    b = aimed([0.0])
    zero = RayBundle(b.origins, b.directions, 0.0, b.grid_index, quad_axes=(0, 1))
    dl = check(zero)
    assert dl.n_imaging == 1 and np.isfinite(dl.spot_rms[0])


def test_a_split_closer_than_its_blur_is_flagged():
    dl = check(aimed([-4.75e-6, 4.75e-6]))  # 9.5 um apart, each half aims at one point
    assert len(dl.splits) == 1 and dl.resolved == []
    s, r1, r2 = dl.splits[0]
    r_half = 0.61 * LAM / np.sin(np.arctan(np.tan(0.08) / 2))
    print(f"\ns = {s * 1e6:.2f} um, r_A along x {r1 * 1e6:.2f} / {r2 * 1e6:.2f} um, "
          f"expected ~{r_half * 1e6:.2f}")  # fmt: skip
    assert s == pytest.approx(9.5e-6, rel=1e-3)
    assert r1 == pytest.approx(r_half, rel=0.1) and r2 == pytest.approx(r_half, rel=0.1)
    assert any("split images" in p for p in dl.problems)
    assert len(dl.flagged_rays) == N * N


def test_a_wide_split_is_a_resolvable_double_image():
    dl = check(aimed([-50e-6, 50e-6]))
    assert dl.splits == [] and len(dl.resolved) == 1
    assert not any("split" in p for p in dl.problems)
    assert any("resolvable double images" in n for n in dl.notes)


def test_analyze_reports_and_flags_the_rays():
    b = aimed([-4.75e-6, 4.75e-6])
    det = sensor()
    res = trace(Scene(1.0), b, det, TraceOptions(wavelength=LAM), warn=False)
    im = analyze([], det, (res, segments(res, b, [])), None, LAM, b, n_sensor=1.0)
    assert im.diffraction is not None and im.diffraction.splits
    assert any(p.startswith("(f)") for p in im.problems)
    assert np.all(res.hits.flags & ValidityFlag.DIFFRACTION_LIMIT)


def test_a_focused_preset_warns_only_at_its_best_focus():
    """grin_lens_focus puts the sensor at the paraxial focus: spherical aberration makes an
    ~11 um spot, above r_A ~4.25 um (no warning). At the best focus the spot is ~2 um."""
    spec = load_preset("grin_lens_focus")
    r = run(spec).first
    stage = r.result.workflow.stage("diffraction_limit")
    assert stage.params["imaging families"] == "1"
    assert not any("(f)" in w for w in r.warnings)
    p, v = r.result.hits.positions, r.result.hits.directions
    zs = np.linspace(p[:, 2].mean() - 3e-4, p[:, 2].mean() + 1e-4, 4001)
    X = p[:, 0][None] + (zs[:, None] - p[:, 2][None]) * (v[:, 0] / v[:, 2])[None]
    Y = p[:, 1][None] + (zs[:, None] - p[:, 2][None]) * (v[:, 1] / v[:, 2])[None]
    spec.detector.center = [0.0, 0.0, float(zs[np.argmin((X**2 + Y**2).mean(axis=1))])]
    r = run(spec).first
    assert any("(f) sensor diffraction limit" in w for w in r.warnings)


def test_every_preset_still_runs():
    warned = []
    for name in preset_names():
        r = run(load_preset(name)).first
        if any("(f)" in w for w in r.warnings):
            warned.append(name)
    print("\npresets with check (f) warnings:", warned)


def test_a_stop_narrows_the_aperture_used_for_r_A():
    from grinray.expr import compile_transmission
    from grinray.imaging import Stop

    b = aimed([0.0])
    det = sensor()
    res = trace(Scene(1.0), b, det, TraceOptions(wavelength=LAM), warn=False)
    open_r = check(b).r_airy[0]
    a = 0.05 * np.tan(0.08) * 0.8 / 2  # half the cone's radius at z = -40 mm
    iris = Stop(
        "iris",
        np.array([0.0, 0.0, -0.04]),
        compile_transmission(f"step({float(a * a)!r} - x**2 - y**2)"),
    )
    im = analyze([iris], det, (res, segments(res, b, [])), None, LAM, b, n_sensor=1.0)
    print(
        f"\nr_A open {open_r * 1e6:.2f} um, with the iris {im.diffraction.r_airy[0] * 1e6:.2f} um"
    )
    assert im.diffraction.r_airy[0] > 2 * open_r


def test_a_core_and_a_concentric_ring_are_not_a_split():
    from grinray.imaging import _sub_image_pairs

    k = 200
    ring = 5e-6 * np.column_stack([np.cos(np.linspace(0, 2 * np.pi, k, endpoint=False)),
                                   np.sin(np.linspace(0, 2 * np.pi, k, endpoint=False))])  # fmt: skip
    uv = np.vstack([np.zeros((k, 2)), ring])
    d = aimed([0.0]).directions[: 2 * k]
    assert _sub_image_pairs(uv, d, np.full(2 * k, 1 / (2 * k)), sensor(), LAM, 1.0, 1e-6) == []


def test_grouping_many_coincident_hits_is_fast():
    import time

    from grinray.imaging import _sub_image_pairs

    k = 3000
    uv = np.vstack([np.zeros((k, 2)), np.tile([9.5e-6, 0.0], (k, 1))])
    d = np.tile(aimed([0.0]).directions, (2 * k // (N * N) + 1, 1))[: 2 * k]
    t0 = time.perf_counter()
    pairs = _sub_image_pairs(uv, d, np.full(2 * k, 1 / (2 * k)), sensor(), LAM, 1.0, 1e-6)
    took = time.perf_counter() - t0
    print(f"\n{2 * k} hits grouped in {took:.3f} s")
    assert len(pairs) == 1 and took < 0.5
