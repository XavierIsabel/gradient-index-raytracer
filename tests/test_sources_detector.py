import numpy as np
import pytest

from grinray import Detector, background_plane, collimated_beam, point_source, random_dot_pattern


def test_collimated_beam_geometry():
    beam = collimated_beam((1, 2, 3), (0, 0, 2), width=0.1, height=0.2, n_u=4, n_v=5, power=2.0)
    assert len(beam) == 30  # 4 x 5 cells -> rays at the 5 x 6 corners
    assert np.allclose(beam.directions, [0, 0, 1])
    assert np.allclose(beam.origins.mean(axis=0), [1, 2, 3])
    assert beam.weights.sum() == pytest.approx(2.0)
    assert beam.grid_shape == (5, 6, 1, 1)


def test_collimated_beam_with_angular_spread():
    beam = collimated_beam((0, 0, 0), (0, 0, 1), 0.01, n_u=3, spread=0.01, n_spread=5)
    angles = np.arccos(beam.directions[:, 2])
    assert angles.max() == pytest.approx(0.01, rel=1e-6)
    assert len(beam) == 16 * 13  # 3 x 3 cells -> 4 x 4 points; 5x5 angular grid -> 13
    assert beam.weights.sum() == pytest.approx(1.0)


def test_point_source_cone_and_grid():
    half = np.deg2rad(10)
    src = point_source((0, 0, 0), (0, 1, 0), half, 9, power=3.0)
    angles = np.arccos(src.directions @ [0, 1, 0])
    assert angles.max() <= half + 1e-12
    assert src.weights.sum() == pytest.approx(3.0)
    assert src.grid_index.shape == (len(src), 2)


def test_background_plane_weights_follow_pattern():
    pattern = random_dot_pattern(6, 5, dot_fraction=0.5, seed=3)
    bg = background_plane((0, 0, -1), (0, 0, 1), 0.1, 0.1, pattern, 0.01, n_cone=3,
                          aim_point=(0, 0, 0))  # fmt: skip
    per_point = np.zeros(pattern.shape)
    np.add.at(per_point, (bg.grid_index[:, 0], bg.grid_index[:, 1]), bg.weights)
    assert np.allclose(per_point / per_point.sum(), pattern / pattern.sum())
    # cones are aimed at the aim point: the central direction of each point hits it
    central = (bg.grid_index[:, 2] == 1) & (bg.grid_index[:, 3] == 1)
    t = -bg.origins[central, 2] / bg.directions[central, 2]
    assert np.allclose(bg.origins[central, :2] + t[:, None] * bg.directions[central, :2], 0)


def test_detector_image_and_noise_statistics():
    det = Detector((0, 0, 1), (0, 0, 1), width=2.0, height=1.0, pixels=(4, 2), u_axis=(1, 0, 0))
    pos = np.array([[-0.9, -0.4, 1], [0.9, 0.4, 1], [0.1, 0.1, 1], [0.12, 0.1, 1], [5.0, 0, 1]])
    k = len(pos)
    z = np.zeros(k)
    hits = det.make_hits(pos, np.tile([0, 0, 1.0], (k, 1)), z, np.ones(k), np.arange(k), z, z, z)
    assert hits.on_sensor.tolist() == [True, True, True, True, False]
    img = det.image(hits)
    assert img.shape == (2, 4)
    assert img.sum() == pytest.approx(4.0)
    assert img[0, 0] == 1 and img[1, 3] == 1 and img[1, 2] == 2
    stats = det.pixel_statistics(hits)
    assert stats.lit_pixels == 3
    assert stats.max_relative_noise == pytest.approx(1.0)
    assert stats.min_rays_per_lit_pixel == 1
