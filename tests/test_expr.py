"""User expressions: whitelist, exact derivatives, caching."""

import numpy as np
import pytest

from grinray.expr import ExpressionError, compile_expression, compile_state, free_names

RNG = np.random.default_rng(3)


def finite_differences(c, pts, h=1e-6):
    grad = np.zeros((len(pts), 3))
    hess = np.zeros((len(pts), 3, 3))
    for a in range(3):
        e = np.zeros(3)
        e[a] = h
        vp, gp, _ = c.evaluate(pts + e)
        vm, gm, _ = c.evaluate(pts - e)
        grad[:, a] = (vp - vm) / (2 * h)
        hess[:, :, a] = (gp - gm) / (2 * h)
    return grad, hess


def test_value_gradient_hessian_match_finite_differences():
    c = compile_expression("exp(-(x**2 + 2*y**2)/0.01**2)*sin(30*z) + x*y - sqrt(1 + z**2)")
    pts = RNG.uniform(-0.01, 0.01, (50, 3))
    v, g, h = c.evaluate(pts, hessian=True)
    x, y, z = pts.T
    expected = np.exp(-(x**2 + 2 * y**2) / 1e-4) * np.sin(30 * z) + x * y - np.sqrt(1 + z**2)
    assert np.allclose(v, expected, rtol=1e-12, atol=1e-14)
    g_fd, h_fd = finite_differences(c, pts)
    assert np.allclose(g, g_fd, rtol=1e-5, atol=1e-6)
    assert np.allclose(h, h_fd, rtol=1e-4, atol=1e-2)
    assert np.allclose(h, np.swapaxes(h, 1, 2))


def test_constant_broadcasts_and_is_marked_constant():
    c = compile_expression("1.225")
    v, g, h = c.evaluate(np.zeros((4, 3)), hessian=True)
    assert v.shape == (4,) and np.all(v == 1.225)
    assert np.all(g == 0) and np.all(h == 0)
    assert c.is_constant and c.constant_value() == 1.225


def test_caret_means_power_and_whitespace_is_ignored():
    a = compile_expression("x^2")
    b = compile_expression("  x**2 ")
    pts = np.array([[3.0, 0, 0]])
    assert a.evaluate(pts)[0][0] == 9.0
    assert compile_expression("x**2") is b  # cached on normalised text


def test_abs_has_finite_hessian():
    c = compile_expression("abs(x)")
    v, _g, h = c.evaluate(np.array([[-2.0, 0, 0], [0.0, 0, 0]]), hessian=True)
    assert v.tolist() == [2.0, 0.0]
    assert np.all(np.isfinite(h))


@pytest.mark.parametrize(
    "text",
    [
        "__import__('os').system('true')",
        "x.real",
        "foo + 1",
        "1 if x else 2",
        "lambda: 1",
        "'a'",
        "exp",
        "pi(1)",
        "exp(",
        "[x]",
        "x < 1",
        "exp(x, base=2)",
        "",
    ],
)
def test_rejected_expressions(text):
    with pytest.raises(ExpressionError):
        compile_expression(text)


def test_unknown_name_is_named_in_the_message():
    with pytest.raises(ExpressionError, match="'rho0'"):
        compile_expression("rho0*x")


def test_compiled_expressions_and_components_pickle():
    import pickle

    from grinray.lens import GrinRodLens

    c = compile_expression("x*exp(-y**2)")
    assert pickle.loads(pickle.dumps(c)) is c  # rebuilt through the cache
    rod = GrinRodLens.from_focal_length(0.05, 1.5, 5e-3, 0.02, 0.0, 25e-6).component()
    again = pickle.loads(pickle.dumps(rod))
    p = np.array([[1e-3, 0.0, 0.01]])
    assert again.n(p)[0] == rod.n(p)[0]


from grinray.expr import compile_transmission


def test_transmission_step_and_shapes():
    iris = compile_transmission("step(0.005**2 - x**2 - y**2)")
    x = np.array([0.0, 0.004, 0.006, 0.005])
    assert iris.evaluate(x, np.zeros(4)).tolist() == [1.0, 1.0, 0.0, 0.0]  # step(0) = 0
    graded = compile_transmission("0.5 + x/0.001")
    assert graded.evaluate(np.array([0.0005]), np.array([0.0]))[0] == pytest.approx(1.0)
    const = compile_transmission("1")
    assert const.evaluate(np.zeros(3), np.zeros(3)).shape == (3,)


def test_transmission_rejects_z_and_components_reject_step():
    with pytest.raises(ExpressionError, match="'z'"):
        compile_transmission("step(z)")
    with pytest.raises(ExpressionError, match="only allowed in stop transmissions"):
        compile_expression("1 + step(x)")


def test_transmission_complex_values_raise_value_error_and_pickle():
    import pickle

    with pytest.raises(ValueError, match="complex"):
        compile_transmission("sqrt(-1)").evaluate(np.zeros(1), np.zeros(1))
    t = compile_transmission("step(x)")
    assert pickle.loads(pickle.dumps(t)) is t


def test_free_names_lists_the_state_symbols_used():
    assert free_names("p*0.029/(8.314*T) + x") == {"p", "T", "x"}
    assert free_names("1.5 + 0.01/(lam*1e6)**2") == {"lam"}
    with pytest.raises(ExpressionError):
        free_names("foo + 1")


def test_compile_state_value_and_derivatives_at_a_fixed_wavelength():
    f = compile_state("x*T**2 + p/T + 1e-12/lam**2", lam=500e-9)
    xyz = np.array([[0.1, 0.0, 0.0], [0.2, 1.0, 0.0]])
    T, p = np.array([300.0, 310.0]), np.array([1e5, 2e5])
    v, d1, d2 = f.evaluate(xyz, T, p, hessian=True)
    assert v == pytest.approx(xyz[:, 0] * T**2 + p / T + 1e-12 / 500e-9**2)
    assert d1[:, 0] == pytest.approx(T**2)  # ∂/∂x
    assert d1[:, 3] == pytest.approx(2 * xyz[:, 0] * T - p / T**2)  # ∂/∂T
    assert d1[:, 4] == pytest.approx(1 / T)  # ∂/∂p
    assert d2[:, 0, 3] == pytest.approx(2 * T) and d2[:, 3, 0] == pytest.approx(2 * T)
    assert d2[:, 3, 3] == pytest.approx(2 * xyz[:, 0] + 2 * p / T**3)
    assert d2[:, 3, 4] == pytest.approx(-1 / T**2)


def test_compile_state_is_picklable_and_cached():
    import pickle

    f = compile_state("T*lam", lam=6e-7)
    g = pickle.loads(pickle.dumps(f))
    assert g.lam == 6e-7
    assert g.evaluate(np.zeros((1, 3)), np.ones(1), np.ones(1), False)[0][0] == pytest.approx(6e-7)
    assert compile_state("T*lam", lam=6e-7) is f
