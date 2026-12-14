"""The composed field f(x, y, z, T(x, y, z), p(x, y, z)) and the chain rule."""

import numpy as np
import pytest

from grinray.component import ExpressionScalar, SampledScalar
from grinray.expr import compile_state
from grinray.state import ConstantScalar, StateScalar

PLUME_T = "300 + 300*exp(-(x**2 + y**2 + z**2)/(2*0.015**2))"
RHO_TP = "p*0.029/(8.314462618*T)"
RHO_DIRECT = f"101325.0*0.029/(8.314462618*({PLUME_T}))"


def pts(m=40, seed=0):
    return np.random.default_rng(seed).uniform(-0.03, 0.03, (m, 3))


def test_ideal_gas_through_a_T_field_equals_the_hand_written_density():
    composed = StateScalar(
        compile_state(RHO_TP, 550e-9), ExpressionScalar(PLUME_T), ConstantScalar(101325.0)
    )
    direct = ExpressionScalar(RHO_DIRECT)
    u = pts()
    a, b = composed.evaluate(u, True), direct.evaluate(u, True)
    for x, y in zip(a, b):  # to 1e-12 of each quantity's scale (entries near 0 included)
        assert np.abs(x - y).max() <= 1e-12 * np.abs(y).max()
    print(f"\n[state] max |ΔHessian| = {np.abs(a[2] - b[2]).max():.2e}")


@pytest.mark.parametrize("sampled", [False, True])
def test_chain_rule_matches_finite_differences(sampled):
    Tf = ExpressionScalar("300 + 1e4*x*y + 50*z")
    if sampled:  # T from samples: the spline supplies ∇T and its Hessian
        g = np.linspace(-0.04, 0.04, 17)
        X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
        Tf = SampledScalar(300 + 1e4 * X * Y + 50 * Z, (0.08, 0.08, 0.08))
    pf = ExpressionScalar("1e5 + 1e6*x**2")
    f = StateScalar(compile_state("x*T**2/p + sin(1e3*y)*T + z*p", 6e-7), Tf, pf)
    u, h = pts(10, 1) * 0.5, 1e-6
    _, g_, H = f.evaluate(u, True)
    for a in range(3):
        e = np.zeros(3)
        e[a] = h
        vp, gp, _ = f.evaluate(u + e, False)
        vm, gm, _ = f.evaluate(u - e, False)
        # central differences err by O(h²) (~2e-7 of the scale here, from sin(1e3*y))
        assert np.abs((vp - vm) / (2 * h) - g_[:, a]).max() <= 1e-6 * np.abs(g_).max()
        assert np.abs((gp - gm) / (2 * h) - H[:, a, :]).max() <= 1e-6 * np.abs(H).max()


def test_last_T_and_p_are_kept_for_range_checks():
    f = StateScalar(compile_state("T + p", 5e-7), ExpressionScalar("300 + x"), ConstantScalar(2.0))
    f.evaluate(np.array([[1.0, 0, 0], [2.0, 0, 0]]), False)
    assert f.last_T.tolist() == [301.0, 302.0] and f.last_p.tolist() == [2.0, 2.0]
