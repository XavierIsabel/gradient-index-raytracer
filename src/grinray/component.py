"""Components: boxes of matter with their own refractive index.

A component is an axis-aligned box (centre c, size s). Inside it the index
n_in comes from the matter it holds, as a function of the local coordinates
u = r − c:

- species: L(u) = Σ_i K_i ρ_i(u),  n_in = √((1 + 2L)/(1 − L))  (Lorentz-Lorenz)
- direct index: n_in(u) given.

Each ρ_i or n_in is a user expression (exact symbolic derivatives, ``grinray.expr``)
or samples in an array spanning the box (cubic B-spline, ``grinray.spline``).
Towards the six faces n blends to the ambient index over the ramp width l_r:

    n = n_amb + W(u)·(n_in − n_amb),
    W = Π_a S((s_a/2 + u_a)/l_r) · S((s_a/2 − u_a)/l_r),

with S the C² smoothstep, so n, ∇n and the Hessian are continuous across the
box surface and equal the ambient values there. W, ∇W and its Hessian are
closed form.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import sympy as sp
from numpy.typing import ArrayLike

from grinray.expr import Compiled, X, Y, Z, compile_expression
from grinray.medium import smoothstep5
from grinray.ranges import format_range
from grinray.spline import CubicBSpline3D
from grinray.state import ConstantScalar, StateScalar
from grinray.workflow import Stage, fmt

STEPS_PER_RAMP = 5  # a step inside a face ramp is at most ramp / 5: every ramp is resolved
STEPS_PER_SAMPLE = 2  # inside sampled data a step is at most half a grid spacing
DEFAULT_RAMP_SAMPLES = 4.0  # a grid's default face ramp: 4 grid spacings ...
DEFAULT_RAMP_MAX = 0.25  # ... but at most a quarter of the box's smallest size

_LL_ASSUMPTIONS = [
    ("K per species from its stated formula at the line's wavelength (and T, p)"),
    "species refractions add (Σ K_i ρ_i)",
]


class ExpressionScalar:
    """A scalar field given by an expression of the local x, y, z (metres)."""

    method = "symbolic derivatives (SymPy, exact)"

    def __init__(self, text: str):
        self.compiled = compile_expression(text)
        self.label = self.compiled.text

    def evaluate(self, u: np.ndarray, hessian: bool):
        return self.compiled.evaluate(u, hessian)


class SampledScalar:
    """Samples on a regular grid spanning the box, smoothed by a cubic B-spline."""

    method = "cubic B-spline of the samples (grid values = control points)"

    def __init__(self, values: ArrayLike, size: ArrayLike, source: str = "array"):
        values = np.asarray(values, dtype=float)
        if values.ndim != 3:
            raise ValueError(f"{source}: expected a 3D array, got shape {values.shape}")
        size = np.broadcast_to(np.asarray(size, dtype=float), (3,))
        self.spacing = size / (np.array(values.shape) - 1)
        self.spline = CubicBSpline3D(values, self.spacing, -size / 2)
        self.values = values
        self.label = f"{source} ({' × '.join(map(str, values.shape))} samples)"

    def evaluate(self, u: np.ndarray, hessian: bool):
        return self.spline.evaluate(u, hessian)


@dataclass
class Species:
    """One kind of matter in a component: its density and specific refraction fields."""

    density: object  # scalar field of ρ (kg/m³): evaluate(u, hessian) -> (v, g, H)
    k: object  # scalar field of K (m³/kg), usually K(lam, T, p) composed with T, p
    label: str = "species"


def lorentz_lorenz(L, gL, HL):
    """n(L) = √((1 + 2L)/(1 − L)) with gradient and Hessian by the chain rule."""
    if not np.all(np.isfinite(L)):
        raise ValueError("K*rho is not a finite number somewhere (NaN or inf)")
    if np.any(L >= 1.0):
        raise ValueError(f"K*rho >= 1 (max {L.max():.6g}): Lorentz-Lorenz index undefined")
    if np.any(L <= -0.5):
        raise ValueError(f"K*rho <= -0.5 (min {L.min():.6g}) gives n^2 <= 0")
    one_m = 1.0 - L
    n = np.sqrt((1.0 + 2.0 * L) / one_m)
    d1 = 1.5 / (n * one_m**2)
    g = d1[:, None] * gL
    if HL is None:
        return n, g, None
    d2 = 1.5 * (-d1 / (n**2 * one_m**2) + 2.0 / (n * one_m**3))
    h = d2[:, None, None] * gL[:, :, None] * gL[:, None, :] + d1[:, None, None] * HL
    return n, g, h


class Component:
    """A box of matter; see the module docstring for the index model."""

    def __init__(
        self,
        center: ArrayLike,
        size: ArrayLike,
        ramp: float,
        n_ambient: float,
        *,
        species: list[Species] | None = None,
        index: ExpressionScalar | SampledScalar | None = None,
        name: str = "component",
        surfaces: tuple[str, ...] | list[str] = (),
        sharp: bool = False,
    ):
        if (species is None) == (index is None):
            raise ValueError("give either species or index, not both")
        if species is not None and not species:
            raise ValueError("at least one species is required")
        self.center = np.broadcast_to(np.asarray(center, dtype=float), (3,)).copy()
        self.size = np.broadcast_to(np.asarray(size, dtype=float), (3,)).copy()
        if np.any(self.size <= 0):
            raise ValueError(f"box size must be positive, got {self.size.tolist()}")
        if not 0 < ramp < 0.5 * self.size.min():
            raise ValueError(
                f"ramp width must satisfy 0 < ramp < half the smallest box size "
                f"({0.5 * self.size.min():.3g} m), got {ramp:.3g} m"
            )
        if n_ambient <= 0:
            raise ValueError("ambient index must be positive")
        self.ramp = float(ramp)
        self.n_ambient = float(n_ambient)
        self.species = species
        self.index = index
        self.name = name
        self.warnings: list[str] = []
        # (what, source, ranges, spec path of the ranges)
        self.conditions: list[tuple[str, str, list[dict], str]] = []
        self.state_fields: tuple | None = None  # (T field, p field) of the local coordinates
        self.field_warnings: list[tuple[str, str]] = []  # (spec path, message)
        self.box_state: dict[str, tuple[float, float]] = {}  # T, p over the box
        self.lam: float | None = None  # the wavelength line the fields were built at
        # extra bounding surfaces g_k > 0 (local coordinates) and their distance d_k = g/|∇g|
        self.surface_texts = [str(t) for t in surfaces]
        self.surfaces = [compile_expression(t) for t in self.surface_texts]
        self.distances = [_distance(c.text) for c in self.surfaces]
        self.sharp = bool(sharp)

    @classmethod
    def from_grid(
        cls,
        values: ArrayLike,
        spacing: ArrayLike,
        origin: ArrayLike,
        n_ambient: float,
        *,
        k: float | None = None,
        ramp: float | None = None,
        name: str = "grid",
    ) -> Component:
        """Box exactly covering a grid of index values (``k`` None) or densities."""
        values = np.asarray(values, dtype=float)
        spacing = np.broadcast_to(np.asarray(spacing, dtype=float), (3,))
        size = (np.array(values.shape) - 1) * spacing
        center = np.asarray(origin, dtype=float) + size / 2
        if ramp is None:
            ramp = min(DEFAULT_RAMP_SAMPLES * float(spacing.max()),
                       DEFAULT_RAMP_MAX * float(size.min()))  # fmt: skip
        data = SampledScalar(values, size, source="array")
        if k is None:
            return cls(center, size, ramp, n_ambient, index=data, name=name)
        return cls(
            center,
            size,
            ramp,
            n_ambient,
            species=[Species(data, ConstantScalar(k), name)],
            name=name,
        )

    # --- geometry -----------------------------------------------------------
    @property
    def lo(self) -> np.ndarray:
        return self.center - self.size / 2

    @property
    def hi(self) -> np.ndarray:
        return self.center + self.size / 2

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.lo, self.hi

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Which points lie in the box (faces included)."""
        return np.all((points >= self.lo) & (points <= self.hi), axis=-1)

    def state_at(self, points: np.ndarray):
        """(mask, T, p): which points lie in the matter (box and shape), and T, p there."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        mask = self.contains(pts)
        if mask.any():
            rows = np.flatnonzero(mask)
            mask[rows[self.inside_value(pts[rows] - self.center)[0] <= 0]] = False
        if self.state_fields is None or not mask.any():
            return mask, np.zeros(0), np.zeros(0)
        u = pts[mask] - self.center
        Tf, pf = self.state_fields
        return mask, Tf.evaluate(u, False)[0], pf.evaluate(u, False)[0]

    def _scalars(self):
        """Every scalar field n depends on, including the T and p fields inside composed
        fields (a sampled T needs the same step cap as any sampled data)."""
        fields = (
            [f for s in self.species for f in (s.density, s.k)] if self.species else [self.index]
        )
        out = []
        while fields:
            f = fields.pop(0)
            out.append(f)
            if isinstance(f, StateScalar):
                fields += [f.T, f.p]
        return out

    @property
    def face_step(self) -> float:
        """Largest step inside a face ramp (m)."""
        return self.ramp / STEPS_PER_RAMP

    def step_regions(self) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """(lo, hi, largest step) boxes: the six face slabs (h ≤ ramp/5) and, for sampled
        data, the whole box (h ≤ dx/2). Sharp components use ``local_step_cap`` instead of
        face slabs."""
        out = []
        if not self.sharp:
            for a in range(3):
                for side in (0, 1):
                    lo, hi = self.lo.copy(), self.hi.copy()
                    if side == 0:
                        hi[a] = lo[a] + self.ramp
                    else:
                        lo[a] = hi[a] - self.ramp
                    out.append((lo, hi, self.face_step))
        spacings = [s.spacing.min() for s in self._scalars() if isinstance(s, SampledScalar)]
        if spacings:
            out.append((self.lo, self.hi, float(min(spacings)) / STEPS_PER_SAMPLE))
        return out

    # --- index --------------------------------------------------------------
    def inner(self, u: np.ndarray, hessian: bool):
        """n_in, ∇n_in, Hessian at local points u (no face blending)."""
        if self.index is not None:
            n, g, h = self.index.evaluate(u, hessian)
            if not np.all(np.isfinite(n)):
                raise ValueError("n is not a finite number somewhere (NaN or inf)")
            if np.any(n <= 0):
                raise ValueError(f"n <= 0 somewhere (min {n.min():.6g})")
            return n, g, h
        m = len(u)
        L, gL = np.zeros(m), np.zeros((m, 3))
        HL = np.zeros((m, 3, 3)) if hessian else None
        for spc in self.species:
            rho, gr, hr = spc.density.evaluate(u, hessian)
            k, gk, hk = spc.k.evaluate(u, hessian)
            L += k * rho
            gL += k[:, None] * gr + rho[:, None] * gk
            if hessian:
                HL += (k[:, None, None] * hr + rho[:, None, None] * hk
                       + gk[:, :, None] * gr[:, None, :] + gr[:, :, None] * gk[:, None, :])  # fmt: skip
        return lorentz_lorenz(L, gL, HL)

    def window(self, u: np.ndarray, hessian: bool):
        """W(u), ∇W and its Hessian (see module docstring)."""
        half, r = self.size / 2, self.ramp
        w = np.empty((len(u), 3))
        dw = np.empty((len(u), 3))
        d2w = np.empty((len(u), 3))
        for a in range(3):
            s1, ds1, dds1 = smoothstep5((half[a] + u[:, a]) / r)
            s2, ds2, dds2 = smoothstep5((half[a] - u[:, a]) / r)
            w[:, a] = s1 * s2
            dw[:, a] = (ds1 * s2 - s1 * ds2) / r
            d2w[:, a] = (dds1 * s2 - 2.0 * ds1 * ds2 + s1 * dds2) / r**2
        W = w.prod(axis=1)
        others = [(1, 2), (0, 2), (0, 1)]
        gW = np.stack([dw[:, a] * w[:, b] * w[:, c] for a, (b, c) in enumerate(others)], -1)
        if not hessian:
            return W, gW, None
        H = np.empty((len(u), 3, 3))
        for a, (b, c) in enumerate(others):
            H[:, a, a] = d2w[:, a] * w[:, b] * w[:, c]
        for a, b, c in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
            H[:, a, b] = H[:, b, a] = dw[:, a] * dw[:, b] * w[:, c]
        return W, gW, H

    def shape_window(self, u: np.ndarray, hessian: bool):
        """Box window times Π_k S(d_k / ramp) for the extra surfaces (smooth components)."""
        W, gW, HW = self.window(u, hessian)
        r = self.ramp
        for dist in self.distances:
            d, gd, hd = dist.evaluate(u, hessian)
            d = np.nan_to_num(d, nan=np.inf)  # ∇g = 0 (an axis or centre): deep inside or out
            s, ds, dds = smoothstep5(d / r)
            flat = (ds == 0) & (dds == 0)  # outside the ramp the factor is constant
            gd = np.where(flat[:, None], 0.0, gd)
            if hessian:
                hd = np.where(flat[:, None, None], 0.0, hd)
            gF = (ds / r)[:, None] * gd
            if hessian:
                HF = (dds / r**2)[:, None, None] * gd[:, :, None] * gd[:, None, :] \
                    + (ds / r)[:, None, None] * hd  # fmt: skip
                HW = (W[:, None, None] * HF + s[:, None, None] * HW
                      + gW[:, :, None] * gF[:, None, :] + gF[:, :, None] * gW[:, None, :])  # fmt: skip
            gW = W[:, None] * gF + s[:, None] * gW
            W = W * s
        return W, gW, HW

    def inside_value(self, u: np.ndarray):
        """min over the box planes and the surfaces of g (> 0 inside), and the gradient of
        the one that is smallest (it points into the component)."""
        half = self.size / 2
        vals = [half + u, half - u]  # (M, 3) each: planes lo and hi of every axis
        cand = np.concatenate(vals, axis=1)  # (M, 6)
        grads = np.zeros((len(u), 6 + len(self.surfaces), 3))
        for a in range(3):
            grads[:, a, a], grads[:, 3 + a, a] = 1.0, -1.0
        cols = [cand]
        for k, dist in enumerate(self.distances):  # distances, so all candidates are in metres
            v, g, _ = dist.evaluate(u, False)
            cols.append(np.nan_to_num(v, nan=np.inf)[:, None])  # ∇g = 0: far from the surface
            grads[:, 6 + k] = np.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
        allv = np.concatenate(cols, axis=1)
        k = np.argmin(allv, axis=1)
        return allv[np.arange(len(u)), k], grads[np.arange(len(u)), k]

    def surface_curvature(self, u: np.ndarray) -> np.ndarray:
        """Largest principal curvature (1/m) of the surface nearest to each point (0 for the
        box planes): |tangential Hessian of g| / |∇g|."""
        kappa = np.zeros(len(u))
        if not self.surfaces:
            return kappa
        s, _ = self.inside_value(u)
        for c in self.surfaces:
            v, gr, hs = c.evaluate(u, True)
            on = np.isclose(v, s)
            if not on.any():
                continue
            gn = np.linalg.norm(gr[on], axis=1)
            nh = gr[on] / gn[:, None]
            proj = np.eye(3) - nh[:, :, None] * nh[:, None, :]
            ht = proj @ hs[on] @ proj
            kappa[on] = np.abs(np.linalg.eigvalsh(ht)).max(axis=1) / gn
        return kappa

    def distance(self, u: np.ndarray) -> np.ndarray:
        """Estimated distance to the nearest bounding surface (box planes exact)."""
        half = self.size / 2
        d = np.min(np.abs(np.concatenate([half + u, half - u], axis=1)), axis=1)
        for dist in self.distances:
            d = np.minimum(d, np.abs(np.nan_to_num(dist.evaluate(u, False)[0], nan=np.inf)))
        return d

    def local_step_cap(self, u: np.ndarray) -> np.ndarray | None:
        """Step limit for points inside the box, or None (box slabs suffice)."""
        if self.sharp:
            return np.maximum(self.distance(u), self.face_step)
        if not self.distances:
            return None
        d = np.min([np.abs(np.nan_to_num(dist.evaluate(u, False)[0], nan=np.inf))
                    for dist in self.distances], axis=0)  # fmt: skip
        return np.maximum(d - self.ramp, 0.0) + self.face_step

    def evaluate(self, points: ArrayLike, hessian: bool = False):
        """``(n, grad n, Hessian or None)`` at points inside the box."""
        u = np.asarray(points, dtype=float).reshape(-1, 3) - self.center
        m = len(u)
        n = np.full(m, self.n_ambient)
        g = np.zeros((m, 3))
        h = np.zeros((m, 3, 3)) if hessian else None
        if self.sharp:  # n jumps at the surface; the tracer refracts there
            inside = self.inside_value(u)[0] > 0
            if inside.any():
                n_in, g_in, h_in = self.inner(u[inside], hessian)
                n[inside], g[inside] = n_in, g_in
                if hessian:
                    h[inside] = h_in
            return n, g, h
        W, gW, HW = self.shape_window(u, hessian)
        sel = W > 0  # outside the shape n_in need not even be defined
        if not sel.any():
            return n, g, h
        u, W, gW = u[sel], W[sel], gW[sel]
        HW = HW[sel] if hessian else None
        n_in, g_in, h_in = self.inner(u, hessian)
        d = n_in - self.n_ambient
        n[sel] = self.n_ambient + W * d
        g[sel] = W[:, None] * g_in + d[:, None] * gW
        if hessian:
            h[sel] = (W[:, None, None] * h_in + gW[:, :, None] * g_in[:, None, :]
                      + g_in[:, :, None] * gW[:, None, :] + d[:, None, None] * HW)  # fmt: skip
        return n, g, h

    def n(self, points: ArrayLike) -> np.ndarray:
        """n at one point (3,) or at points (M, 3)."""
        return self.evaluate(np.atleast_2d(points))[0]

    def face_mismatch(self, samples: int = 17) -> float:
        """Largest |n_in − n_amb| on the box surface (before blending); 0 for curved or sharp
        components, whose surfaces are meant to separate different media."""
        if self.sharp or self.surfaces:
            return 0.0
        t = np.linspace(-0.5, 0.5, samples)
        a, b = np.meshgrid(t, t, indexing="ij")
        a, b = a.ravel(), b.ravel()
        worst = 0.0
        for axis in range(3):
            i, j = [k for k in range(3) if k != axis]
            for side in (-0.5, 0.5):
                u = np.zeros((len(a), 3))
                u[:, axis] = side * self.size[axis]
                u[:, i], u[:, j] = a * self.size[i], b * self.size[j]
                worst = max(worst, float(np.abs(self.inner(u, False)[0] - self.n_ambient).max()))
        return worst

    # --- self-description ------------------------------------------------------
    def describe(self) -> list[Stage]:
        params: dict[str, str] = {}
        if self.species:
            for i, sp in enumerate(self.species, 1):
                params[f"species {i} ({sp.label}): ρ"] = sp.density.label + " kg/m³"
                params[f"species {i}: K"] = sp.k.label + " m³/kg"
            model = "Lorentz-Lorenz: n = √((1+2L)/(1−L)), L = Σ Kᵢ ρᵢ"
            what = ("The index follows from the matter in the box: each species' density is "
                    "multiplied by its specific refraction K, the products are added, and "
                    "Lorentz-Lorenz turns the sum into n.")  # fmt: skip
            assumptions = list(_LL_ASSUMPTIONS)
        else:
            params["n(x, y, z)"] = self.index.label
            model = "index given directly"
            what = "The refractive index inside the box is given directly as a function of x, y, z."
            assumptions = []
        for what, source, ranges, _path in self.conditions:
            valid = ", ".join(format_range(r["var"], r["min"], r["max"]) for r in ranges)
            params[f"{what}: source"] = source or "(not stated)"
            params[f"{what}: valid for"] = valid or "(no ranges stated)"
        if self.state_fields is not None:
            Tf, pf = self.state_fields
            params["T(x, y, z)"] = Tf.label + " K"
            params["p(x, y, z)"] = pf.label + " Pa"
            for var, unit in (("T", "K"), ("p", "Pa")):
                if var in self.box_state:
                    params[f"{var} in the box"] = format_range(var, *self.box_state[var])
        if self.lam is not None:
            params["wavelength"] = f"{self.lam * 1e9:.2f} nm (vacuum)"
        methods = {s.method for s in self._scalars()}
        params["evaluated by"] = "; ".join(sorted(methods))
        params["coordinates"] = "x, y, z in m from the box centre"
        index = Stage(
            key="index", title=f"Index of {self.name}", model=model, what=what, params=params,
            assumptions=assumptions, code="grinray.component.Component.inner", kind="input",
        )  # fmt: skip
        faces = Stage(
            key="faces",
            title="Faces blended to ambient",
            model="n = n_amb + W·(n_in − n_amb), W = Π S((s/2 ± u)/l_r)",
            what="Towards the six faces of the box the index ramps smoothly (C²) to the "
            "ambient value over the ramp width, so the component has no sharp surface: "
            "a face whose index differs from ambient acts as a thin gradient layer.",
            params={
                "box centre": f"{np.round(self.center, 9).tolist()} m",
                "box size": f"{np.round(self.size, 9).tolist()} m",
                "ramp width l_r": fmt(self.ramp, "m"),
                "n_ambient": fmt(self.n_ambient, digits=9),
            },
            assumptions=["no sharp interfaces: surfaces are modelled as smooth ramps"],
            code="grinray.component.Component.window",
            warnings=list(self.warnings),
        )
        return [index, faces]


@lru_cache(maxsize=256)
def _distance(text: str) -> Compiled:
    """d = g / |∇g|: first-order distance to the surface g = 0 (exact for planes)."""
    g = compile_expression(text).expr
    grad = [sp.diff(g, v) for v in (X, Y, Z)]
    return Compiled(f"distance to {text} = 0", g / sp.sqrt(sum(c**2 for c in grad)))
