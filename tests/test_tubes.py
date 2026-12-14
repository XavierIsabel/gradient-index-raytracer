"""Ray tubes: exact deposit of each tube's power over the quadrilateral of its rays."""

import time

import numpy as np
import pytest

from grinray.sources import collimated_beam, point_source
from grinray.tubes import clip_areas, deposit, tube_corners, tube_power


def grid_tubes(n, size):
    """(n+1)² rays at the corners of an n × n grid over size × size, and its n² tubes."""
    t = np.linspace(-size / 2, size / 2, n + 1)
    u, v = np.meshgrid(t, t, indexing="ij")
    uv = np.column_stack([u.ravel(), v.ravel()])
    ids = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    corners = np.stack([ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]], -1).reshape(-1, 4)
    return uv, corners


def test_clip_areas_of_a_triangle_in_boxes():
    tri = np.array([[[0, 0], [1, 0], [0, 1]]], float)
    assert clip_areas(tri, np.array([[0, 1, 0, 1]], float))[0] == pytest.approx(0.5)
    assert clip_areas(tri, np.array([[0, 0.5, 0, 0.5]], float))[0] == pytest.approx(0.25)
    assert clip_areas(tri, np.array([[0.5, 1, 0.5, 1]], float))[0] == pytest.approx(0.0)
    assert clip_areas(tri, np.array([[2, 3, 2, 3]], float))[0] == 0.0


@pytest.mark.parametrize("pixels", [64, 100, 1000])
def test_a_uniform_beam_is_uniform_whatever_the_pixels(pixels):  # Review Focus 4
    size, n, power = 0.025, 10, 1.0
    uv, corners = grid_tubes(n, size)
    p = np.full(len(corners), power / n**2)
    t0 = time.perf_counter()
    img, st = deposit(uv, corners, p, size, size, (pixels, pixels), np.ones(len(uv), bool))
    dt = time.perf_counter() - t0
    print(f"\n[tubes] {pixels}² pixels: {dt:.2f} s, total {img.sum():.12f}")
    assert img.sum() == pytest.approx(power, rel=1e-12)
    assert np.allclose(img, power / pixels**2, rtol=1e-9)
    assert st.deposited == n**2 and st.dropped == 0 and st.power_on_sensor == pytest.approx(power)
    assert dt < 2.0


def test_zero_area_tube_goes_to_its_pixel():  # Review Focus 1
    uv = np.array([[0.001, 0.001]] * 4)
    img, _ = deposit(uv, np.array([[0, 1, 2, 3]]), np.array([2.0]), 0.01, 0.01, (10, 10),
                      np.ones(4, bool))  # fmt: skip
    assert np.isfinite(img).all() and img.sum() == pytest.approx(2.0)
    assert img[6, 6] == pytest.approx(2.0)


def test_off_sensor_power_is_reported():  # Review Focus 2
    uv, corners = grid_tubes(2, 0.02)
    img, st = deposit(uv + [0.005, 0.0], corners, np.full(4, 0.25), 0.02, 0.02, (20, 20),
                      np.ones(len(uv), bool))  # fmt: skip
    assert img.sum() == pytest.approx(0.75) and st.power_on_sensor == pytest.approx(0.75)
    assert st.power_in == pytest.approx(1.0)


def test_undetected_corner_drops_the_tube():
    uv, corners = grid_tubes(2, 0.02)
    det = np.ones(len(uv), bool)
    det[0] = False
    uv[0] = np.nan
    img, st = deposit(uv, corners, np.full(4, 0.25), 0.02, 0.02, (20, 20), det)
    assert st.dropped == 1 and st.power_dropped == pytest.approx(0.25)
    assert img.sum() == pytest.approx(0.75)


def test_folded_tube_is_deposited_over_its_area_and_bow_ties_are_counted():
    uv = np.array([[0.0, 0.0], [0.004, 0.0], [0.004, 0.004], [0.0, 0.004]])
    img, st = deposit(uv[::-1].copy(), np.array([[0, 1, 2, 3]]), np.array([1.0]), 0.01, 0.01,
                      (10, 10), np.ones(4, bool))  # fmt: skip
    assert img.sum() == pytest.approx(1.0) and st.distorted == 0
    bow = uv[[0, 1, 3, 2]]  # corners 2 and 3 swapped: self-intersecting
    img, st = deposit(bow, np.array([[0, 1, 2, 3]]), np.array([1.0]), 0.01, 0.01, (10, 10),
                      np.ones(4, bool))  # fmt: skip
    assert img.sum() == pytest.approx(1.0) and st.distorted == 1


def test_a_collimated_beam_has_rays_at_cell_corners_and_cell_tubes():
    b = collimated_beam((0, 0, 0), (0, 0, 1), 0.025, 0.025, n_u=10, n_v=10, power=1.0)
    assert len(b) == 121
    x = np.unique(np.round(b.origins[:, 0], 12))
    assert x[0] == pytest.approx(-0.0125) and np.allclose(np.diff(x), 0.0025) and 0.0 in x
    t = tube_corners(b)
    assert len(t) == 100
    assert np.allclose(tube_power(b.weights, t), 0.01) and b.weights.sum() == pytest.approx(1.0)


def test_a_circular_beam_keeps_whole_cells_and_conserves_power():
    b = collimated_beam((0, 0, 0), (0, 0, 1), 0.02, n_u=10, aperture="circle", power=2.0)
    t = tube_corners(b)
    assert np.all(np.hypot(*b.origins[:, :2].T) <= 0.01 + 1e-12)
    assert tube_power(b.weights, t).sum() == pytest.approx(2.0)
    assert b.weights.sum() == pytest.approx(2.0)


def test_a_single_row_has_no_tubes():  # a line of rays has no area
    b = collimated_beam((0, 0, 0), (0, 0, 1), 0.016, 0.0, n_u=15, n_v=1)
    assert len(b) == 16 and len(tube_corners(b)) == 0
    assert np.allclose(b.origins[:, 1], 0.0)


def test_point_source_tubes_share_the_cone_power():
    b = point_source((0, 0, 0), (0, 0, 1), 0.05, 11)
    t = tube_corners(b)
    p = tube_power(b.weights, t)
    assert len(t) > 0 and p.sum() <= b.weights.sum() + 1e-12


@pytest.mark.parametrize("n_cone", [5, 9])
def test_cone_families_keep_all_their_power(n_cone):
    from grinray.sources import background_plane, random_dot_pattern
    from grinray.tubes import ray_families

    pattern = random_dot_pattern(4, 4, 0.5, seed=2)
    b = background_plane((0, 0, 0), (0, 0, 1), 0.01, 0.01, pattern, 0.02, n_cone)
    t = tube_corners(b)
    p = tube_power(b.weights, t, ray_families(b))
    assert p.sum() == pytest.approx(b.weights.sum(), rel=1e-12)
    ps = point_source((0, 0, 0), (0, 0, 1), 0.05, 7)
    tp = tube_power(ps.weights, tube_corners(ps), ray_families(ps))
    assert tp.sum() == pytest.approx(ps.weights.sum(), rel=1e-12)
