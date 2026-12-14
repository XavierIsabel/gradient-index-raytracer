"""Components: materials, face window, Lorentz-Lorenz chain rule, sampled data."""

import numpy as np
import pytest

from grinray.component import Component, ExpressionScalar, SampledScalar, Species, lorentz_lorenz
from grinray.medium import index_from_k_rho, specific_refraction
from grinray.state import ConstantScalar

RNG = np.random.default_rng(7)


def fd(f, pts, h=1e-7):
    """Central differences of f(points) -> (v, g, H): returns (grad from v, hess from g)."""
    g = np.zeros((len(pts), 3))
    hh = np.zeros((len(pts), 3, 3))
    for a in range(3):
        e = np.zeros(3)
        e[a] = h
        vp, gp, _ = f(pts + e, False)
        vm, gm, _ = f(pts - e, False)
        g[:, a] = (vp - vm) / (2 * h)
        hh[:, :, a] = (gp - gm) / (2 * h)
    return g, hh


def bump(n_amb=1.0, dn=0.01, size=(0.02, 0.02, 0.03), ramp=2e-3):
    expr = f"{n_amb} + {dn}*exp(-(x**2 + y**2 + z**2)/(2*0.003**2))"
    return Component((0.001, -0.002, 0.01), size, ramp, n_amb, index=ExpressionScalar(expr))


def test_window_is_one_inside_zero_on_faces_and_smooth():
    c = bump()
    inside = np.array([[0.0, 0.0, 0.0]])
    w, dw, hw = c.window(inside, True)
    assert w[0] == 1.0 and np.all(dw == 0) and np.all(hw == 0)
    face = np.array([[0.01, 0.0, 0.0], [0.0, -0.01, 0.005], [0.003, 0.002, 0.015]])
    w, dw, hw = c.window(face, True)
    assert np.allclose(w, 0) and np.allclose(dw, 0) and np.allclose(hw, 0)
    pts = RNG.uniform(-0.0099, 0.0099, (40, 3)) * [1, 1, 1.5]
    g_fd, h_fd = fd(lambda p, _h: c.window(p, True), pts)
    _, g, h = c.window(pts, True)
    assert np.allclose(g, g_fd, atol=1e-4 * np.abs(g).max())
    assert np.allclose(h, h_fd, atol=1e-3 * np.abs(h).max())


def test_evaluate_matches_formula_and_derivatives():
    c = bump(n_amb=1.0003)
    pts = c.center + RNG.uniform(-1, 1, (60, 3)) * c.size / 2
    n, g, h = c.evaluate(pts, hessian=True)
    u = pts - c.center
    n_in = 1.0003 + 0.01 * np.exp(-(u**2).sum(1) / (2 * 0.003**2))
    w = c.window(u, False)[0]
    assert np.allclose(n, 1.0003 + w * (n_in - 1.0003), rtol=1e-13)
    g_fd, h_fd = fd(lambda p, hs: c.evaluate(p, True), pts)
    assert np.allclose(g, g_fd, rtol=1e-4, atol=1e-3)
    assert np.allclose(h, h_fd, rtol=1e-3, atol=1.0)


def test_lorentz_lorenz_chain_rule():
    rng = np.random.default_rng(1)
    L = rng.uniform(0.0, 0.3, 20)
    gL = rng.normal(size=(20, 3))
    HL = rng.normal(size=(20, 3, 3))
    HL = HL + np.swapaxes(HL, 1, 2)
    n, g, h = lorentz_lorenz(L, gL, HL)
    assert np.allclose(n, index_from_k_rho(L))
    eps = 1e-7
    d1 = (index_from_k_rho(L + eps) - index_from_k_rho(L - eps)) / (2 * eps)
    eps2 = 1e-4  # second differences need a larger step to beat roundoff
    d2 = (index_from_k_rho(L + eps2) - 2 * n + index_from_k_rho(L - eps2)) / eps2**2
    assert np.allclose(g, d1[:, None] * gL, rtol=1e-6)
    expected = d2[:, None, None] * gL[:, :, None] * gL[:, None, :] + d1[:, None, None] * HL
    assert np.allclose(h, expected, rtol=1e-3, atol=1e-6)


def test_species_mixture_equals_sum_of_k_rho():
    k_air, k_he = specific_refraction(1.000293, 1.225), specific_refraction(1.000035, 0.1786)
    c = Component((0, 0, 0), (0.02,) * 3, 1e-3, 1.0, species=[
        Species(ExpressionScalar("1.2*(1 - exp(-(x**2+y**2)/0.002**2))"), ConstantScalar(k_air), "air"),
        Species(ExpressionScalar("0.17*exp(-(x**2+y**2)/0.002**2)"), ConstantScalar(k_he), "helium"),
    ])  # fmt: skip
    u = np.array([[0.0, 0.0, 0.0], [0.001, 0.0005, 0.0]])
    n_in = c.inner(u, False)[0]
    r2 = (u[:, :2] ** 2).sum(1)
    L = k_air * 1.2 * (1 - np.exp(-r2 / 0.002**2)) + k_he * 0.17 * np.exp(-r2 / 0.002**2)
    assert np.allclose(n_in, index_from_k_rho(L), rtol=1e-14)


def test_sampled_data_spans_the_box_and_matches_expression_for_linear_data():
    size = np.array([0.02, 0.01, 0.03])
    shape = (11, 6, 16)
    axes = [np.linspace(-s / 2, s / 2, k) for s, k in zip(size, shape)]
    xx, _yy, zz = np.meshgrid(*axes, indexing="ij")
    rho = 1.2 + 3.0 * xx - 2.0 * zz  # linear: reproduced exactly away from the edge cells
    s = SampledScalar(rho, size, source="test")
    assert np.allclose(s.spacing, size / (np.array(shape) - 1))
    u = RNG.uniform(-1, 1, (30, 3)) * (size / 2 - s.spacing) * 0.99
    v, g, _ = s.evaluate(u, False)
    assert np.allclose(v, 1.2 + 3.0 * u[:, 0] - 2.0 * u[:, 2], atol=1e-12)
    assert np.allclose(g, [3.0, 0.0, -2.0], atol=1e-10)


def test_face_mismatch_and_step_regions():
    c = Component((0, 0, 0), (0.02, 0.02, 0.02), 1e-3, 1.0, index=ExpressionScalar("1.5"))
    assert c.face_mismatch() == pytest.approx(0.5)
    regions = c.step_regions()
    assert len(regions) == 6 and all(cap == pytest.approx(2e-4) for *_, cap in regions)
    grid = Component.from_grid(np.ones((5, 5, 5)), 1e-3, (0, 0, 0), 1.0)
    assert any(cap == pytest.approx(5e-4) for *_, cap in grid.step_regions())
    assert np.allclose(grid.bounds[1] - grid.bounds[0], 4e-3)


def test_invalid_geometry_and_values_raise():
    with pytest.raises(ValueError, match="ramp"):
        Component((0, 0, 0), (0.002, 0.02, 0.02), 1e-3, 1.0, index=ExpressionScalar("1"))
    c = Component((0, 0, 0), (0.02,) * 3, 1e-3, 1.0, index=ExpressionScalar("-1 + x"))
    with pytest.raises(ValueError, match="n <= 0"):
        c.evaluate(np.zeros((1, 3)))
    too_dense = Component((0, 0, 0), (0.02,) * 3, 1e-3, 1.0,
                          species=[Species(ExpressionScalar("1e5"), ConstantScalar(1e-4), "x")])  # fmt: skip
    with pytest.raises(ValueError, match="K\\*rho >= 1"):
        too_dense.evaluate(np.zeros((1, 3)))


def test_describe_names_the_method_and_the_warnings():
    c = bump()
    c.warnings.append("faces differ")
    stages = c.describe()
    assert [s.key for s in stages] == ["index", "faces"]
    assert "symbolic" in stages[0].params["evaluated by"]
    assert stages[1].warnings == ["faces differ"]
    assert c.describe()[0] is not stages[0]  # fresh objects every call


def test_scene_warns_about_face_mismatch_and_matches_ambient_at_the_surface():
    import warnings as w

    from grinray import Scene, ValidityWarning

    c = Component((0, 0, 0), (0.02,) * 3, 3e-3, 1.0, index=ExpressionScalar("1.2"))
    scene = Scene(1.0)
    with pytest.warns(ValidityWarning, match="ramps to ambient"):
        scene.add(c)
    face = np.array([[0.01, 0.0, 0.0], [0.0, -0.01, 0.003]])
    n, g, h = scene.evaluate(face, hessian=True)
    assert np.allclose(n, 1.0) and np.allclose(g, 0.0) and np.allclose(h, 0.0)
    assert scene.n([[0.0, 0.0, 0.0]])[0] == pytest.approx(1.2)
    quiet = Component((0.05, 0, 0), (0.02,) * 3, 3e-3, 1.0, index=ExpressionScalar("1.0"))
    with w.catch_warnings():
        w.simplefilter("error", ValidityWarning)
        scene.add(quiet)
    with pytest.raises(ValueError, match="overlaps"):
        scene.add(Component((0.005, 0, 0), (0.02,) * 3, 3e-3, 1.0, index=ExpressionScalar("1")))


def test_repeated_describe_keeps_keys_stable():
    from grinray import Detector, collimated_beam, trace
    from tests.scenes import scene_with

    scene = scene_with(1.0, bump())
    det = Detector((0, 0, 0.05), (0, 0, 1), 0.02, 0.02, (4, 4))
    beam = collimated_beam((0, 0, -0.01), (0, 0, 1), 0.004, n_u=3)
    r1 = trace(scene, beam, det, warn=False)
    r2 = trace(scene, beam, det, warn=False)
    keys1 = [s.key for s in r1.workflow.stages]
    assert keys1 == [s.key for s in r2.workflow.stages]
    assert "component0.index" in keys1 and not any("component0.component0" in k for k in keys1)


# --- curved shapes ---------------------------------------------------------------


def sphere(sharp, n="1.5", r=0.004, ramp=5e-4):
    return Component((0, 0, 0), (0.01, 0.01, 0.01), ramp, 1.0, index=ExpressionScalar(n),
                     surfaces=[f"{r}**2 - x**2 - y**2 - z**2"], sharp=sharp, name="ball")  # fmt: skip


def test_smooth_region_is_ambient_outside_and_c2_in_the_ramp():
    c = sphere(False)
    n, g, _ = c.evaluate(np.array([[0.0045, 0, 0], [0, 0.0049, 0.0001], [0, 0, 0]]))
    assert n[0] == 1.0 and n[1] == 1.0 and np.allclose(g[:2], 0) and n[2] == pytest.approx(1.5)
    pts = RNG.uniform(-1, 1, (40, 3))
    pts = pts / np.linalg.norm(pts, axis=1, keepdims=True) * 0.00375  # inside the ramp shell
    g_fd, h_fd = fd(lambda p, _h: c.evaluate(p, True), pts)
    _, g, h = c.evaluate(pts, True)
    assert np.allclose(g, g_fd, rtol=1e-4, atol=1e-3 * np.abs(g).max())
    assert np.allclose(h, h_fd, rtol=1e-3, atol=1e-3 * np.abs(h).max())


def test_sharp_region_jumps_and_reports_the_normal():
    c = sphere(True)
    n, g, h = c.evaluate(np.array([[0.0039, 0, 0], [0.0041, 0, 0]]), hessian=True)
    assert n.tolist() == [1.5, 1.0] and np.all(g == 0) and np.all(h == 0)
    s, normal = c.inside_value(np.array([[0.004, 0.0, 0.0], [0.0, 0.0, 0.0049]]))
    assert abs(s[0]) < 1e-12 and s[1] < 0  # on the sphere; outside it (inside the box)
    assert np.allclose(normal[0] / np.linalg.norm(normal[0]), [-1, 0, 0])  # grad points inward
    # first-order estimate g/|grad g|: good near the surface, where step caps need it
    assert c.distance(np.array([[0.0038, 0, 0]]))[0] == pytest.approx(0.0002, rel=0.05)


def test_species_k_can_vary_in_space_product_rule():
    from grinray.component import Component, ExpressionScalar, Species

    rho = ExpressionScalar("1 + x")
    k = ExpressionScalar("1e-4*(1 + 2*y)")
    comp = Component((0, 0, 0), (1, 1, 1), 0.1, 1.0, species=[Species(rho, k, "s")])
    u = np.array([[0.1, 0.2, 0.0]])
    n, g, _ = comp.inner(u, True)
    L = 1e-4 * (1 + 2 * 0.2) * 1.1
    assert n[0] == pytest.approx(np.sqrt((1 + 2 * L) / (1 - L)))
    h = 1e-6
    for a in range(3):
        e = np.zeros((1, 3))
        e[0, a] = h
        fd = (comp.inner(u + e, False)[0] - comp.inner(u - e, False)[0]) / (2 * h)
        assert fd[0] == pytest.approx(g[0, a], rel=1e-6, abs=1e-12)
