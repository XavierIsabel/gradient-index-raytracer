"""Validity ranges of expressions: which stated ranges a seen span leaves, and their text."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import sympy as sp

from grinray.expr import STATE_NAMES, ExpressionError, normalise, parse

GRID = 17  # odd: the box centre is a grid point
FINE = 1025  # points along one axis when the GRID³ grid misses a thin shape
BOUNDARY_TOL = 1e-9  # × box size: points this far outside the shape still lie on its boundary
UNIFORM_T_TOL = 1e-9  # K: a T span or offset smaller than this is no change


def outside(ranges, var: str, lo: float, hi: float) -> list:
    """The ranges of ``var`` that the span [lo, hi] leaves (empty: all satisfied)."""
    return [r for r in ranges if r.var == var and (lo < r.min or hi > r.max)]


def format_range(var: str, lo: float, hi: float) -> str:
    """'λ 230–1690 nm', 'T 233.15–373.15 K', 'p 1e+04–1.4e+05 Pa'."""
    if var == "lam":
        return f"λ {lo * 1e9:.4g}–{hi * 1e9:.4g} nm"
    if var == "T":
        return f"T {lo:.6g}–{hi:.6g} K"
    return f"{var} {lo:.3g}–{hi:.3g} Pa"


def _grid(k: tuple[int, int, int]) -> np.ndarray:
    """Points of a k[0] × k[1] × k[2] grid over the unit box centred on 0, shape (N, 3)."""
    axes = [np.linspace(-0.5, 0.5, n) for n in k]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def state_span(comp, k: int = GRID) -> dict[str, tuple[float, float]]:
    """Min and max of T and p over the matter: points of a k³ grid over the box that lie in
    the shape or on its boundary (faces included, so a linear T reports its true extremes).

    If no grid point lies there (a shape thinner than the grid spacing), the grid is refined
    to ``FINE`` points along each axis in turn. Empty: nothing could be sampled."""
    tol = BOUNDARY_TOL * float(np.max(comp.size))
    Tf, pf = comp.state_fields
    tries = [(k, k, k)] + [tuple(FINE if a == b else k for b in range(3)) for a in range(3)]
    inside = []
    for shape in tries:
        u = _grid(shape) * comp.size
        u = u[comp.inside_value(u)[0] >= -tol]
        if len(u):
            inside.append(u)
            if shape == tries[0]:
                break
    if not inside:
        return {}
    u = np.concatenate(inside)
    T, p = Tf.evaluate(u, False)[0], pf.evaluate(u, False)[0]
    return {"T": (float(T.min()), float(T.max())), "p": (float(p.min()), float(p.max()))}


def box_range_warnings(comp) -> list[tuple[str, str]]:
    """(spec path, message) for every stated T or p range that the box leaves."""
    out = []
    for what, source, ranges, path in comp.conditions:
        objs = [SimpleNamespace(**r) for r in ranges]
        for var in ("T", "p"):
            if var not in comp.box_state:
                continue
            lo, hi = comp.box_state[var]
            for r in outside(objs, var, lo, hi):
                out.append((path, (
                    f"{what} in component '{comp.name}' is valid for "
                    f"{format_range(var, r.min, r.max)}, but somewhere in the box "
                    f"{format_range(var, lo, hi)} ({source or 'no source'})")))  # fmt: skip
    return out


def pair_mismatch(assumed: str, rho: str) -> bool:
    """K was paired with ``assumed`` and ρ is something else (after simplification)."""
    if not assumed.strip():
        return False
    try:
        a, b = (parse(normalise(s), STATE_NAMES) for s in (assumed, rho))
    except ExpressionError:
        return False  # an invalid ρ is reported as an error elsewhere
    return sp.simplify(a - b) != 0


def expansion_warning(comp, rho: str, label: str) -> str | None:
    """ρ expands with T but the box and surfaces keep their size."""
    from grinray.eos import linear_expansion_params, linear_in_T

    if "T" not in comp.box_state:
        return None  # nothing sampled: reported by the "could not sample" warning
    lo, hi = comp.box_state["T"]
    params = linear_expansion_params(rho)
    if params is not None:
        _, alpha, T_ref = params
        dT = max(abs(lo - T_ref), abs(hi - T_ref))
        if hi - lo <= UNIFORM_T_TOL and dT <= UNIFORM_T_TOL:
            return None
        return (f"component '{comp.name}': ρ of '{label}' expands with T (α = {alpha:.3g}/K) "
                f"but the geometry is not expanded: at ΔT = {dT:.3g} K from T_ref = "
                f"{T_ref:.2f} K the box and its surfaces would be larger by α·ΔT = "
                f"{alpha * dT:.2e}; the expanded matter would displace ambient, so an optical "
                f"path of about (n − n_amb)·α·t·ΔT through a thickness t is missing")  # fmt: skip
    if linear_in_T(rho) and hi - lo > UNIFORM_T_TOL:
        return (f"component '{comp.name}': ρ of '{label}' is linear in T and T varies "
                f"({format_range('T', lo, hi)}), but the geometry is not expanded")  # fmt: skip
    return None


class StateSpans:
    """Per ray and component: min and max of T and p at accepted step ends inside it.

    Rays that never enter a component keep the span (+inf, -inf) there and are not counted.
    """

    VARS = ("T", "p")

    def __init__(self, components, m: int):
        self.track = [
            i for i, c in enumerate(components) if c.state_fields is not None
            and any(r["var"] in self.VARS for _, _, rs, _ in c.conditions for r in rs)
        ]  # fmt: skip
        self.lo = np.full((len(components), 2, m), np.inf)
        self.hi = np.full((len(components), 2, m), -np.inf)

    def update(self, components, rows: np.ndarray, points: np.ndarray) -> None:
        """Record T and p at ``points`` (one per ray in ``rows``)."""
        for i in self.track:
            mask, T, p = components[i].state_at(points)
            if not T.size:
                continue
            r = rows[mask]
            for q, v in enumerate((T, p)):
                self.lo[i, q, r] = np.minimum(self.lo[i, q, r], v)
                self.hi[i, q, r] = np.maximum(self.hi[i, q, r], v)

    def problems(self, components) -> tuple[list[str], np.ndarray]:
        """Problem texts (one per stated range some rays left) and a bool per ray."""
        bad_any = np.zeros(self.lo.shape[2], dtype=bool)
        out = []
        for i in self.track:
            c = components[i]
            for what, source, ranges, _path in c.conditions:
                objs = [SimpleNamespace(**r) for r in ranges]
                for q, var in enumerate(self.VARS):
                    lo, hi = self.lo[i, q], self.hi[i, q]
                    seen = np.isfinite(lo)
                    if not seen.any():
                        continue
                    for r in outside(objs, var, lo[seen].min(), hi[seen].max()):
                        bad = seen & ((lo < r.min) | (hi > r.max))
                        bad_any |= bad
                        out.append(
                            f"{int(bad.sum())} rays saw {what} in component '{c.name}' "
                            f"outside {format_range(var, r.min, r.max)}: where the light went "
                            f"{format_range(var, lo[bad].min(), hi[bad].max())} "
                            f"({source or 'no source'})")  # fmt: skip
        return out, bad_any
