import numpy as np
import pytest

from grinray.spline import CubicBSpline3D


@pytest.fixture
def random_spline():
    rng = np.random.default_rng(0)
    values = rng.normal(size=(9, 7, 11))
    return CubicBSpline3D(values, (0.1, 0.2, 0.05), (0, -1, 2)), values, rng


def _points_inside(spline, rng, m):
    lo = spline.origin
    hi = lo + (np.array(spline.shape) - 1) * spline.spacing
    return lo + rng.uniform(size=(m, 3)) * (hi - lo)


def test_bspline_never_leaves_data_range(random_spline):
    """Spec test (h)."""
    spline, values, rng = random_spline
    pts = _points_inside(spline, rng, 200_000)
    # also hit the faces and corners exactly
    lo, hi = spline.origin, spline.origin + (np.array(spline.shape) - 1) * spline.spacing
    pts[:8] = [[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])]
    v = spline.evaluate(pts)[0]
    print(
        f"\n[h] data range [{values.min():.6f}, {values.max():.6f}], "
        f"spline range over 2e5 points [{v.min():.6f}, {v.max():.6f}]"
    )
    assert v.min() >= values.min() - 1e-12
    assert v.max() <= values.max() + 1e-12


def test_gradient_and_hessian_are_derivatives(random_spline):
    spline, _, rng = random_spline
    pts = _points_inside(spline, rng, 200)
    eps = 1e-6
    _, grad, hess = spline.evaluate(pts, hessian=True)
    for k, e in enumerate(np.eye(3)):
        vp, gp, _ = spline.evaluate(pts + eps * e)
        vm, gm, _ = spline.evaluate(pts - eps * e)
        assert np.abs(grad[:, k] - (vp - vm) / (2 * eps)).max() < 1e-5
        assert np.abs(hess[:, :, k] - (gp - gm) / (2 * eps)).max() < 1e-3
    assert np.allclose(hess, np.swapaxes(hess, 1, 2))


def test_reproduces_linear_data_in_interior():
    dx = 0.1
    shape = (8, 8, 8)
    axes = [dx * np.arange(s) for s in shape]
    x = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    f = 1.0 + 2.0 * x[..., 0] - 3.0 * x[..., 1] + 0.5 * x[..., 2]
    spline = CubicBSpline3D(f, dx)
    pts = 0.2 + np.random.default_rng(1).uniform(size=(100, 3)) * 0.3  # >= 2 cells from faces
    v, g, h = spline.evaluate(pts, hessian=True)
    assert np.allclose(v, 1.0 + pts @ [2.0, -3.0, 0.5], atol=1e-13)
    assert np.allclose(g, [2.0, -3.0, 0.5], atol=1e-12)
    assert np.abs(h).max() < 1e-10
