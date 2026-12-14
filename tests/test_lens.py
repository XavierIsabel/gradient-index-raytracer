import numpy as np
import pytest

from grinray import GrinRodLens, paraxial
from tests.scenes import test_lens


def test_g_solves_focal_length_equation():
    lens = GrinRodLens.from_focal_length(0.1, 1.5, 12.5e-3, 0.02, 0.25, 50e-6, 1.0)
    assert 1.0 / (1.5 * lens.g * np.sin(lens.g * 0.02)) == pytest.approx(0.1, rel=1e-12)
    assert lens.focal_length == pytest.approx(0.1, rel=1e-12)


def test_unreachable_focal_length_raises():
    with pytest.raises(ValueError, match="shorter"):
        GrinRodLens.from_focal_length(1e-4, 1.5, 1e-3, 0.02, 0.0, 1e-5)


@pytest.mark.parametrize("z_rel", [-5e-6, 3e-6, 0.01, 0.02 - 4e-6, 0.02 + 7e-6])
def test_gradient_and_hessian_match_finite_differences(z_rel):
    lens = test_lens(ramp=20e-6).component()
    rng = np.random.default_rng(2)
    pts = np.column_stack([rng.uniform(-3e-3, 3e-3, (50, 2)), np.full(50, z_rel)])
    _n, g, h = lens.evaluate(pts, hessian=True)
    eps = np.array([1e-7, 1e-7, 1e-10])
    for k in range(3):
        e = np.eye(3)[k] * eps[k]
        np_, gp, _ = lens.evaluate(pts + e)
        nm, gm, _ = lens.evaluate(pts - e)
        assert np.allclose(g[:, k], (np_ - nm) / (2 * eps[k]), rtol=1e-5, atol=1e-6)
        assert np.allclose(h[:, :, k], (gp - gm) / (2 * eps[k]), rtol=1e-4, atol=1e-2)


def test_index_profile_and_ramps():
    lens = test_lens(ramp=20e-6)
    rod = lens.component()
    inside = rod.evaluate(np.array([[1e-3, 0.0, 0.01]]))[0][0]
    assert inside == pytest.approx(lens.n_rod(1e-3))
    before = rod.evaluate(np.array([[1e-3, 0.0, lens.z_start]]))[0][0]
    assert before == pytest.approx(1.0)
    mid_face = rod.evaluate(np.array([[0.0, 0.0, lens.z_entry]]))[0][0]
    assert mid_face == pytest.approx(0.5 * (1.0 + lens.n0))


def test_paraxial_image_of_infinity_is_back_focus():
    lens = test_lens()
    far = lens.image_plane_z(-1e9)
    assert far - lens.z_exit == pytest.approx(lens.back_focal_distance, rel=1e-6)


def test_matrices_have_unit_determinant():
    for m in (paraxial.free_space(0.3, 1.2), paraxial.grin_rod(1.5, 20.0, 0.02)):
        assert np.linalg.det(m) == pytest.approx(1.0)


def test_lens_component_has_the_rod_profile_inside():
    lens = test_lens()
    c = lens.component()
    rho = 0.6 * lens.radius
    p = np.array([[rho, 0.0, lens.z_entry + 0.5 * lens.length]])
    assert c.n(p)[0] == pytest.approx(lens.n0 * (1 - 0.5 * lens.g**2 * rho**2), rel=1e-12)
    assert c.bounds[0][2] == pytest.approx(lens.z_start)
    assert c.bounds[1][2] == pytest.approx(lens.z_end)
