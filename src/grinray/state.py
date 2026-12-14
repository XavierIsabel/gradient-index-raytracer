"""Composed fields: f(x, y, z, T, p) with T and p themselves fields of position.

The chain rule gives exact derivatives from those of f (SymPy) and of the T and p
fields (SymPy or B-spline):

    ∇F = f_r + f_T ∇T + f_p ∇p
    H_F = f_rr + f_rT ⊗ ∇T + ∇T ⊗ f_rT + f_rp ⊗ ∇p + ∇p ⊗ f_rp
          + f_TT ∇T⊗∇T + f_pp ∇p⊗∇p + f_Tp (∇T⊗∇p + ∇p⊗∇T) + f_T H_T + f_p H_p
"""

from __future__ import annotations

import numpy as np

from grinray.expr import StateCompiled


class ConstantScalar:
    method = "constant"

    def __init__(self, value: float):
        self.value = float(value)
        self.label = f"{self.value:g}"

    def evaluate(self, u: np.ndarray, hessian: bool):
        m = len(u)
        return (np.full(m, self.value), np.zeros((m, 3)),
                np.zeros((m, 3, 3)) if hessian else None)  # fmt: skip


def _outer(a, b):
    return a[:, :, None] * b[:, None, :]


class StateScalar:
    """F(u) = f(u, T(u), p(u)) at the wavelength ``f.lam``."""

    method = "symbolic derivatives (SymPy) composed with the T and p fields (chain rule)"

    def __init__(self, f: StateCompiled, T_field, p_field):
        self.f, self.T, self.p = f, T_field, p_field
        self.label = f.text
        self.last_T = self.last_p = np.zeros(0)

    def evaluate(self, u: np.ndarray, hessian: bool):
        Tv, gT, HT = self.T.evaluate(u, hessian)
        pv, gp, Hp = self.p.evaluate(u, hessian)
        self.last_T, self.last_p = Tv, pv
        v, d1, d2 = self.f.evaluate(u, Tv, pv, hessian)
        fr, fT, fp = d1[:, :3], d1[:, 3], d1[:, 4]
        g = fr + fT[:, None] * gT + fp[:, None] * gp
        if not hessian:
            return v, g, None
        frr, frT, frp = d2[:, :3, :3], d2[:, :3, 3], d2[:, :3, 4]
        fTT, fpp, fTp = d2[:, 3, 3], d2[:, 4, 4], d2[:, 3, 4]
        H = (frr + _outer(frT, gT) + _outer(gT, frT) + _outer(frp, gp) + _outer(gp, frp)
             + fTT[:, None, None] * _outer(gT, gT) + fpp[:, None, None] * _outer(gp, gp)
             + fTp[:, None, None] * (_outer(gT, gp) + _outer(gp, gT))
             + fT[:, None, None] * HT + fp[:, None, None] * Hp)  # fmt: skip
        return v, g, H
