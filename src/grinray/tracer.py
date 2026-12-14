"""Adaptive ray propagation through a ``Scene``.

State per ray: position r, ray vector p = n * (unit direction) with |p| = n,
and the optical path length. With s the geometric arc length,

    dr/ds = p / n,     dp/ds = grad n,     dOPL/ds = n.

Integration uses the embedded Dormand-Prince 5(4) Runge-Kutta pair with
per-ray adaptive steps. The error is controlled per unit step: a step of
length h may commit an error of at most tol * h / S in each component, where
S is the path-length scale of the scene, so that the accumulated error over
a whole path stays below tol. Defaults: OPL lambda0/1000, position
lambda0/100, p 1e-9.

On top of error control, steps are capped so thin regions are never jumped
over: h <= l_r/5 inside component face ramps and h <= dx/2 inside sampled
components, and a step taken outside such a region may reach at most one
cap-length into it.

One iteration of the loop in ``trace`` takes these steps for every active ray:

1. trial step: one DP5(4) step, cut short where it would cross a sharp surface;
2. error control: accept or reject it and choose the next step length;
3. detector: an accepted step that crosses the sensor plane is shortened to land on it;
4. recording planes: positions on checkpoint and display planes, interpolated;
5. |p| = n(r): the drift | |p| - n(r) | is recorded, then p is rescaled;
6. sharp surfaces: Snell's law or total internal reflection at the surface a step ended on;
7. validity bookkeeping at the new point: the eikonal parameter eta, the
   diffraction feature integrals, and T and p of the component a ray is in
   (min and max per ray and component, ``StateSpans``); it never changes the ray.

Rays stop when they cross the detector plane (located by root-finding on the
step length), leave the world box, or the step size underflows.

Extension points: new surface interactions (reflection) are additional events
next to the detector crossing; absorption and scattering would act on
``weights`` after each accepted step.
"""

from __future__ import annotations

import dataclasses
import time
import warnings
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from grinray.detector import Detector, DetectorHits
from grinray.ranges import StateSpans
from grinray.rays import RayBundle
from grinray.scene import Scene, ValidityWarning
from grinray.validity import (
    CrossingAnalysis,
    FeatureTracker,
    ValidityFlag,
    ValidityReport,
    analyze_crossings,
    slow_variation,
)
from grinray.workflow import Stage, Workflow, fmt

# --- numerical settings -------------------------------------------------------------------

OPL_TOL_PER_WAVELENGTH = 1000  # default whole-path OPL tolerance: λ0 / 1000
POSITION_TOL_PER_WAVELENGTH = 100  # default whole-path position tolerance: λ0 / 100
STEPS_PER_PATH_SCALE = 20  # default largest step: S / 20
MIN_STEP = 1e-13  # × S: a rejected step shorter than this means the ray has failed
ROOT_TOL = 1e-13  # × S: how close a located crossing lies to its plane or surface
STEP_SAFETY = 0.9  # next step = 0.9 × the length the error estimate allows
ERROR_EXPONENT = -0.25  # per-unit-step error of a 4th-order estimate scales as h⁴
STEP_SHRINK_MAX = 0.2  # a step shrinks by at most 5× ...
STEP_GROWTH_MAX = 2.0  # ... and grows by at most 2× from one step to the next
ROUNDOFF = 64 * np.finfo(float).eps  # relative error floor: below it an estimate is roundoff
WORLD_PADDING = 0.05  # the world box extends beyond its content by 5 % of its diagonal ...
WORLD_PADDING_MIN = 1e-6  # ... plus 1 µm
CROSSING_MAX_ITERATIONS = 60  # Illinois iterations to locate a crossing
HERMITE_NEWTON_ITERATIONS = 8  # Newton iterations for a plane inside a cubic step
SURFACE_GAP_PER_PATH_SCALE = 1e-10  # nudge across a sharp surface: at least 1e-10 S ...
SURFACE_GAP_PER_POSITION = 1e-9  # ... and 1e-9 |r| + 1e-12 m (well above position roundoff)
SURFACE_GAP_MIN = 1e-12  # m
CUT_MARGIN_PER_GAP = 4  # a step cut at a surface ends a quarter surface gap before it
CUT_BACKOFF_ATTEMPTS = 60  # doublings of the back-off when a cut step still reaches the surface
SNELL_MIN_RADIUS = 100  # wavelengths: on surfaces curved more tightly Snell's law is not valid

# columns of the ray state y = (r, p, OPL)
R = slice(0, 3)
P = slice(3, 6)
OPL = 6


class RayStatus(IntEnum):
    """Where a ray's trace stopped (ACTIVE while it runs)."""

    ACTIVE = 0
    DETECTED = 1
    BLOCKED = 2  # stopped by a stop (applied after the trace, grinray.imaging)
    EXITED = 3
    FAILED = 4
    MAX_ITERATIONS = 5


@dataclass
class TraceOptions:
    """Numerical and validity-check settings. Lengths in metres."""

    wavelength: float = 550e-9
    opl_tol: float | None = None  # whole-path OPL error; default lambda0 / 1000
    position_tol: float | None = None  # whole-path position error; default lambda0 / 100
    momentum_tol: float = 1e-9  # whole-path error in p (dimensionless)
    path_scale: float | None = None  # S for per-unit-step control; default world diagonal
    h_max: float | None = None  # default S / 20
    eta_max: float = 0.01
    diffraction_phase_min: float = 0.1  # rad
    caustic_tol: float = 0.01
    noise_max: float = 0.1  # median 1/sqrt(rays per lit pixel) above which the verdict warns
    max_iterations: int = 200_000

    def resolved(self, world_diag: float) -> TraceOptions:
        """These options with every default filled in for a world of diagonal ``world_diag``."""
        s = self.path_scale or world_diag
        lam = self.wavelength
        return dataclasses.replace(
            self,
            opl_tol=self.opl_tol if self.opl_tol is not None else lam / OPL_TOL_PER_WAVELENGTH,
            position_tol=(
                self.position_tol
                if self.position_tol is not None
                else lam / POSITION_TOL_PER_WAVELENGTH
            ),
            path_scale=s,
            h_max=self.h_max or s / STEPS_PER_PATH_SCALE,
        )


@dataclass
class TraceResult:
    """Final state, diagnostics and validity report of a trace (length-M arrays)."""

    status: np.ndarray
    positions: np.ndarray
    momenta: np.ndarray
    opl: np.ndarray
    path_length: np.ndarray
    weights: np.ndarray
    n_steps: np.ndarray
    n_rejected: np.ndarray
    max_drift: np.ndarray  # max | |p| - n | before rescaling
    max_rel_drift: np.ndarray
    max_eta: np.ndarray
    fresnel_ratio: np.ndarray
    flags: np.ndarray
    hits: DetectorHits | None
    checkpoint_z: np.ndarray
    checkpoint_positions: np.ndarray  # (C, M, 3), NaN if not reached
    checkpoint_momenta: np.ndarray  # (C, M, 3), p before the |p| = n projection
    checkpoint_opl: np.ndarray  # (C, M)
    crossing: CrossingAnalysis | None
    report: ValidityReport
    options: TraceOptions
    workflow: Workflow = field(default_factory=Workflow)
    display_z: np.ndarray = field(default_factory=lambda: np.zeros(0))
    display_positions: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 3)))
    display_momenta: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 3)))

    @property
    def directions(self) -> np.ndarray:
        return self.momenta / np.linalg.norm(self.momenta, axis=-1, keepdims=True)

    def count(self, status: RayStatus) -> int:
        return int(np.count_nonzero(self.status == status))


# --- Dormand-Prince 5(4) ------------------------------------------------------

_A = [
    [],
    [1 / 5],
    [3 / 40, 9 / 40],
    [44 / 45, -56 / 15, 32 / 9],
    [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
    [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
    [35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
]
_B4 = np.array([5179 / 57600, 0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40])
_E = np.array(_A[6] + [0.0]) - _B4


def _ray_equation(y, n, grad):
    """dy/ds = (p/n, ∇n, n) for y = (r, p, OPL) given n and ∇n at r."""
    return np.column_stack([y[:, P] / n[:, None], grad, n])


def _dopri5(scene: Scene, y, k1, h, stage6: bool = False):
    """One DP5(4) step. Returns (y5, error estimate, n and grad n at y5), plus the position
    of stage 6 if ``stage6``.

    Stage 7 is evaluated at y5 itself (FSAL), so n and grad n there come free. Stage 6 also
    sits at the end of the step (c = 1) but is reached from stages 1-5 alone, so it is the
    first point of the step to meet a sharp surface; y5 then weights its slope by 11/84.
    """
    hh = h[:, None]
    ks = [k1]
    stage_positions = []
    for row in _A[1:]:
        yi = y + hh * sum(a * k for a, k in zip(row, ks) if a != 0.0)
        stage_positions.append(yi[:, R])
        n, g, _ = scene.evaluate(yi[:, R])
        ks.append(_ray_equation(yi, n, g))
    y5 = yi  # last stage input = 5th-order solution
    err = hh * sum(e * k for e, k in zip(_E, ks) if e != 0.0)
    if stage6:
        return y5, err, n, g, stage_positions[4]
    return y5, err, n, g


def _error_norm(y, err, h, tol_r, tol_p, tol_o):
    """Scaled error of a step (<= 1 accepts).

    Per-unit-step control: each component may err by tol * h (tol already
    divided by the path scale), but never less than a few ulps of the state,
    or the estimate would be pure roundoff. For p only the error
    perpendicular to p is controlled: the parallel part changes |p| alone,
    which the projection |p| -> n(r) after every step removes.
    """
    d = y[:, P] / np.linalg.norm(y[:, P], axis=1, keepdims=True)
    err_p = err[:, P]
    err_p_perp = err_p - (err_p * d).sum(axis=1, keepdims=True) * d
    floor_r = ROUNDOFF * np.abs(y[:, R]).max(axis=1)
    floor_p = ROUNDOFF * np.linalg.norm(y[:, P], axis=1)
    floor_o = ROUNDOFF * np.abs(y[:, OPL])
    return np.maximum.reduce(
        [
            np.abs(err[:, R]).max(axis=1) / np.maximum(tol_r * h, floor_r),
            np.abs(err_p_perp).max(axis=1) / np.maximum(tol_p * h, floor_p),
            np.abs(err[:, OPL]) / np.maximum(tol_o * h, floor_o),
        ]
    )


# --- events inside a step -----------------------------------------------------------------


def _find_crossing(position_after, g, g0, g1, h, tol):
    """tau in [0, h] with g(r(tau)) = 0 given a sign change g0 -> g1 (Illinois)."""
    a, fa = np.zeros_like(h), g0.astype(float).copy()
    b, fb = h.copy(), g1.astype(float).copy()
    tau = h.copy()
    todo = np.arange(len(h))
    for _ in range(CROSSING_MAX_ITERATIONS):
        if todo.size == 0:
            break
        a_todo, b_todo, fa_todo, fb_todo = a[todo], b[todo], fa[todo], fb[todo]
        c = b_todo - fb_todo * (b_todo - a_todo) / (fb_todo - fa_todo)
        fc = g(position_after(todo, c))
        tau[todo] = c
        keep_a = np.sign(fc) == np.sign(fb_todo)
        a[todo] = np.where(keep_a, a_todo, b_todo)
        fa[todo] = np.where(keep_a, 0.5 * fa_todo, fb_todo)
        b[todo], fb[todo] = c, fc
        todo = todo[np.abs(fc) > tol]
    return tau


def _hermite_plane_crossing(y0, y1, d0, d1, n0, n1, g0, g1, h, zc):
    """Cubic-Hermite interpolation of (r, p, OPL) to the plane z = zc inside a step.

    Uses the exact end-point derivatives dr/ds = p/n, dp/ds = grad n, dOPL/ds = n.
    """
    z0, z1 = y0[:, 2], y1[:, 2]
    m0, m1 = h * d0[:, 2], h * d1[:, 2]
    th = np.clip((zc - z0) / np.where(z1 != z0, z1 - z0, 1.0), 0.0, 1.0)
    for _ in range(HERMITE_NEWTON_ITERATIONS):
        t2, t3 = th * th, th * th * th
        z = (2 * t3 - 3 * t2 + 1) * z0 + (t3 - 2 * t2 + th) * m0 + (-2 * t3 + 3 * t2) * z1
        z += (t3 - t2) * m1
        dz = (6 * t2 - 6 * th) * z0 + (3 * t2 - 4 * th + 1) * m0 + (-6 * t2 + 6 * th) * z1
        dz += (3 * t2 - 2 * th) * m1
        th = np.clip(th - (z - zc) / np.where(dz != 0, dz, 1.0), 0.0, 1.0)
    t2, t3 = th * th, th * th * th
    h00, h10, h01, h11 = 2 * t3 - 3 * t2 + 1, t3 - 2 * t2 + th, -2 * t3 + 3 * t2, t3 - t2
    hc = h[:, None]
    r = h00[:, None] * y0[:, R] + h10[:, None] * hc * d0 + h01[:, None] * y1[:, R]
    r += h11[:, None] * hc * d1
    p = h00[:, None] * y0[:, P] + h10[:, None] * hc * g0 + h01[:, None] * y1[:, P]
    p += h11[:, None] * hc * g1
    opl = h00 * y0[:, OPL] + h10 * h * n0 + h01 * y1[:, OPL] + h11 * h * n1
    return r, p, opl


def _world_box(scene, rays, detector):
    """Box holding the launch points, the components and the sensor, padded."""
    pts = [rays.origins.min(axis=0), rays.origins.max(axis=0)]
    content = scene.content_bounds()
    if content is not None:
        pts += list(content)
    if detector is not None:
        half = 0.5 * np.hypot(detector.width, detector.height)
        pts += [detector.center - half, detector.center + half]
    lo, hi = np.min(pts, axis=0), np.max(pts, axis=0)
    pad = WORLD_PADDING * np.linalg.norm(hi - lo) + WORLD_PADDING_MIN
    return lo - pad, hi + pad


def _surface_gap(pos, path_scale):
    """Distance (m) by which a ray is nudged across a sharp surface: far above the roundoff
    of the positions and the root finding, far below λ/100."""
    return np.maximum(
        SURFACE_GAP_PER_PATH_SCALE * path_scale,
        SURFACE_GAP_PER_POSITION * np.linalg.norm(pos, axis=1) + SURFACE_GAP_MIN,
    )


def _cut_at_sharp_surfaces(scene, y0, k1, ends, h, tol, path_scale):
    """For every sharp component, rays for which stage 6 or the end point of the step
    (``ends``: both positions) lies on the other side of its surface get the step shortened
    (in place, ``h``) to end a quarter gap before the surface, so that no stage of the step
    sees the jump in n. Returns the component index per ray (−1 if none)."""
    m = len(y0)
    surface = np.full(m, -1)
    best = np.full(m, np.inf)
    for ci, comp in enumerate(scene.components):
        if not comp.sharp:
            continue

        def inside(pts, comp=comp):
            return comp.inside_value(pts - comp.center)[0]

        # depth on the starting side (m, > 0 there) of the more advanced of the two points
        f0 = inside(y0[:, R])
        side = np.where(f0 > 0, 1.0, -1.0)
        depth1 = np.minimum(side * inside(ends[0]), side * inside(ends[1]))
        c = np.flatnonzero(np.where(f0 > 0, depth1 <= 0, depth1 < 0))  # inside means > 0
        if c.size == 0:
            continue
        y0c, k1c, sc = y0[c], k1[c], side[c]

        def depth_after(sel, t, y0c=y0c, k1c=k1c, sc=sc):
            r5, _, _, _, r6 = _dopri5(scene, y0c[sel], k1c[sel], t, stage6=True)
            return np.minimum(sc[sel] * inside(r6), sc[sel] * inside(r5[:, R]))

        d0 = sc * f0[c]
        d1 = depth_after(np.arange(c.size), h[c])
        tau = _find_crossing(depth_after, lambda d: d, d0, d1, h[c], tol)
        # back off to a quarter gap before the surface (inside_value is in metres), beyond
        # the rounding of the stages and the root: a step containing the jump in n is
        # rejected, or accepted with the far side's n, which rescales the tangential p
        margin = _surface_gap(y0c[:, R], path_scale) / CUT_MARGIN_PER_GAP
        for k in range(CUT_BACKOFF_ATTEMPTS):
            short = (depth_after(np.arange(c.size), tau) < margin) & (tau > 0)
            if not short.any():
                break
            tau = np.where(short, np.maximum(tau - margin * 2.0**k, 0.0), tau)
        better = tau < best[c]
        sel = c[better]
        best[sel], surface[sel] = tau[better], ci
    cut = surface >= 0
    h[cut] = best[cut]
    return surface


def _refract(scene, y, n, g, rows, comps, path_scale, lam) -> int:
    """Apply Snell's law (tangential p conserved) or total internal reflection to the rays
    ``rows`` sitting on the surface of sharp component ``comps``; nudge them to the side they
    continue on and re-evaluate n, ∇n there. Returns the number of crossings on surfaces
    curved on a scale below ``SNELL_MIN_RADIUS`` wavelengths (where Snell's law does not
    hold)."""
    curved = 0
    for ci in np.unique(comps):
        comp = scene.components[ci]
        r = rows[comps == ci]
        pos, p = y[r, R], y[r, P]
        u = pos - comp.center
        _, normal = comp.inside_value(u)
        nhat = normal / np.linalg.norm(normal, axis=1, keepdims=True)  # points inside
        pn = np.einsum("ij,ij->i", p, nhat)
        # nudge well beyond the root-finding precision, then read n on the other side from
        # the scene (touching components: the next one's index, not ambient)
        eps = _surface_gap(pos, path_scale)
        across = pos + (eps * np.sign(pn))[:, None] * nhat
        n2 = scene.evaluate(across)[0]
        pt = p - pn[:, None] * nhat
        disc = n2**2 - np.einsum("ij,ij->i", pt, pt)
        through = disc >= 0
        new_p = np.where(through[:, None], pt + (np.sign(pn) * np.sqrt(np.maximum(disc, 0)))[:, None]
                         * nhat, p - 2 * pn[:, None] * nhat)  # fmt: skip
        side = np.where(through, np.sign(pn), -np.sign(pn))  # along +nhat = into the component
        new_pos = pos + (eps * side)[:, None] * nhat
        n_new, g_new, _ = scene.evaluate(new_pos)
        y[r, R] = new_pos
        y[r, P] = new_p * (n_new / np.linalg.norm(new_p, axis=1))[:, None]
        n[r], g[r] = n_new, g_new
        kappa = comp.surface_curvature(u)
        curved += int(np.count_nonzero(kappa * SNELL_MIN_RADIUS * lam > 1))
    return curved


# --- the trace ----------------------------------------------------------------------------


@dataclass
class _Rays:
    """Per-ray state and diagnostics while tracing (length-M arrays)."""

    y: np.ndarray  # (M, 7): r, p, OPL
    n: np.ndarray  # n at r
    grad: np.ndarray  # ∇n at r
    s: np.ndarray  # arc length travelled
    h_next: np.ndarray  # step length to try next
    status: np.ndarray
    n_steps: np.ndarray
    n_rejected: np.ndarray
    max_drift: np.ndarray
    max_rel_drift: np.ndarray
    max_eta: np.ndarray
    plane_positions: np.ndarray  # (planes, M, 3)
    plane_momenta: np.ndarray  # (planes, M, 3)
    plane_opl: np.ndarray  # (planes, M)
    n_sharp: int = 0  # sharp-surface crossings
    n_curved: int = 0  # ... on surfaces curved at ~λ

    @classmethod
    def launch(cls, scene: Scene, rays: RayBundle, n_planes: int, h_max: float) -> _Rays:
        """The state at launch: |p| = n(r), nothing recorded yet."""
        m = len(rays)
        y = np.zeros((m, 7))
        y[:, R] = rays.origins
        n, grad, _ = scene.evaluate(y[:, R])
        y[:, P] = n[:, None] * rays.directions
        return cls(
            y=y,
            n=n,
            grad=grad,
            s=np.zeros(m),
            h_next=np.minimum(h_max, scene.step_cap(y[:, R], rays.directions)),
            status=np.full(m, RayStatus.ACTIVE, dtype=np.int8),
            n_steps=np.zeros(m, dtype=np.int64),
            n_rejected=np.zeros(m, dtype=np.int64),
            max_drift=np.zeros(m),
            max_rel_drift=np.zeros(m),
            max_eta=np.zeros(m),
            plane_positions=np.full((n_planes, m, 3), np.nan),
            plane_momenta=np.full((n_planes, m, 3), np.nan),
            plane_opl=np.full((n_planes, m), np.nan),
        )


@dataclass
class _Step:
    """The accepted steps of one iteration (one row per ray in ``rays``)."""

    rays: np.ndarray  # indices of the rays
    start: np.ndarray  # y at the start
    slope: np.ndarray  # dy/ds at the start
    n_start: np.ndarray
    length: np.ndarray  # h
    end: np.ndarray  # y at the end
    n_end: np.ndarray
    grad_end: np.ndarray
    surface: np.ndarray  # sharp component the step was cut at (−1: none)


def _try_steps(scene, state: _Rays, active, opt: TraceOptions) -> _Step:
    """Trial step and error control (steps 1-2): one DP5(4) step per active ray, cut at
    sharp surfaces; sets the next step length, counts rejections and fails rays whose step
    underflows. Returns the accepted steps."""
    path_scale = opt.path_scale
    y0, n0, grad0 = state.y[active], state.n[active], state.grad[active]
    direction = y0[:, P] / n0[:, None]
    h = np.minimum(np.minimum(state.h_next[active], scene.step_cap(y0[:, R], direction)),
                   opt.h_max)  # fmt: skip
    k1 = _ray_equation(y0, n0, grad0)
    y1, err, n1, g1, stage6 = _dopri5(scene, y0, k1, h, stage6=True)
    h_trial = h.copy()
    # a step across a sharp surface is cut at the surface before the error control
    # judges it (a jump in n inside the step would make every such step fail)
    surface = _cut_at_sharp_surfaces(
        scene, y0, k1, (stage6, y1[:, R]), h, ROOT_TOL * path_scale, path_scale
    )
    cut = np.flatnonzero(surface >= 0)
    if cut.size:
        y1[cut], err[cut], n1[cut], g1[cut] = _dopri5(scene, y0[cut], k1[cut], h[cut])

    e = _error_norm(y0, err, h, opt.position_tol / path_scale, opt.momentum_tol / path_scale,
                    opt.opl_tol / path_scale)  # fmt: skip
    e[h == 0] = 0.0  # a step cut to length 0 is exact (the norm would be 0/0 at s = 0)
    with np.errstate(divide="ignore"):
        factor = np.clip(STEP_SAFETY * e**ERROR_EXPONENT, STEP_SHRINK_MAX, STEP_GROWTH_MAX)
    accepted = e <= 1.0
    # after an accepted cut step, go on with the trial length: the cut one can be tiny (or 0,
    # when the ray starts closer to the surface than the cut margin: it would stall there)
    grow = accepted & (surface >= 0)
    state.h_next[active] = np.where(grow, np.maximum(h * factor, h_trial), h * factor)

    rejected = active[~accepted]
    state.n_rejected[rejected] += 1
    failed = rejected[state.h_next[rejected] < MIN_STEP * path_scale]
    state.status[failed] = RayStatus.FAILED
    return _Step(
        rays=active[accepted], start=y0[accepted], slope=k1[accepted], n_start=n0[accepted],
        length=h[accepted], end=y1[accepted], n_end=n1[accepted], grad_end=g1[accepted],
        surface=surface[accepted],
    )  # fmt: skip


def _land_on_detector(scene, detector, step: _Step, tol) -> np.ndarray:
    """Shorten the steps that cross the sensor plane so they end on it (step 3); returns
    which steps did."""
    hit = np.zeros(step.rays.size, dtype=bool)
    if detector is None:
        return hit
    s0 = detector.signed_distance(step.start[:, R])
    s1 = detector.signed_distance(step.end[:, R])
    c = np.flatnonzero((s0 * s1 < 0) | ((s1 == 0) & (s0 != 0)))
    if c.size == 0:
        return hit
    y0c, k1c = step.start[c], step.slope[c]

    def position_after(sel, t):
        return _dopri5(scene, y0c[sel], k1c[sel], t)[0][:, R]

    tau = _find_crossing(position_after, detector.signed_distance, s0[c], s1[c],
                         step.length[c], tol)  # fmt: skip
    step.end[c], _, step.n_end[c], step.grad_end[c] = _dopri5(scene, y0c, k1c, tau)
    step.length[c] = tau
    hit[c] = True
    return hit


def _record_planes(state: _Rays, step: _Step, planes: np.ndarray) -> None:
    """Interpolate (r, p, OPL) onto every recording plane a step crosses (step 4; the
    first crossing only)."""
    z0, z1 = step.start[:, 2], step.end[:, 2]
    if not (planes.size and z0.size):
        return
    z_lo, z_hi = min(z0.min(), z1.min()), max(z0.max(), z1.max())
    for j in np.flatnonzero((planes >= z_lo) & (planes <= z_hi)):
        zc = planes[j]
        crossed = (z0 - zc) * (z1 - zc) <= 0
        crossed &= (z0 != z1) & np.isnan(state.plane_opl[j, step.rays])
        if not crossed.any():
            continue
        sel = np.flatnonzero(crossed)
        n0, n1 = step.n_start[sel], step.n_end[sel]
        r_c, p_c, o_c = _hermite_plane_crossing(
            step.start[sel], step.end[sel], step.start[sel, P] / n0[:, None],
            step.end[sel, P] / n1[:, None], n0, n1, step.slope[sel, P], step.grad_end[sel],
            step.length[sel], zc,
        )  # fmt: skip
        rows = step.rays[sel]
        state.plane_positions[j, rows] = r_c
        state.plane_momenta[j, rows] = p_c
        state.plane_opl[j, rows] = o_c


def _project_momentum(state: _Rays, step: _Step) -> None:
    """Record the drift of |p| from n(r), then rescale p to |p| = n (step 5)."""
    p_norm = np.linalg.norm(step.end[:, P], axis=1)
    drift = np.abs(p_norm - step.n_end)
    rows = step.rays
    state.max_drift[rows] = np.maximum(state.max_drift[rows], drift)
    state.max_rel_drift[rows] = np.maximum(state.max_rel_drift[rows], drift / step.n_end)
    step.end[:, P] *= (step.n_end / p_norm)[:, None]


def trace(
    scene: Scene,
    rays: RayBundle,
    detector: Detector | None = None,
    options: TraceOptions | None = None,
    checkpoints: list[float] | np.ndarray | None = None,
    warn: bool = True,
    display_planes: list[float] | np.ndarray | None = None,
) -> TraceResult:
    """Trace ``rays`` through ``scene``.

    Parameters
    ----------
    scene:     ambient medium plus components.
    rays:      launch state (a ``RayBundle`` from ``grinray.sources``).
    detector:  sensor plane; rays stop there.
    options:   tolerances, wavelength and validity thresholds.
    checkpoints:
               z values of planes at which ray positions are recorded (by
               interpolation, without stopping the ray). With a structured
               ray grid they feed the ray-crossing / caustic check.
    warn:      emit a ``ValidityWarning`` summarising any failed check.
    display_planes:
               z values where positions are recorded only to draw ray
               paths (``result.display_positions``); they do not take part
               in the crossing check.
    """
    t_start = time.perf_counter()
    world_lo, world_hi = _world_box(scene, rays, detector)
    opt = (options or TraceOptions()).resolved(float(np.linalg.norm(world_hi - world_lo)))
    lam = opt.wavelength
    checkpoint_z = np.sort(np.asarray(checkpoints if checkpoints is not None else [], dtype=float))
    display_z = np.sort(np.asarray(display_planes if display_planes is not None else [], float))
    planes = np.concatenate([checkpoint_z, display_z])  # recorded alike; checkpoints feed check c

    m = len(rays)
    state = _Rays.launch(scene, rays, len(planes), opt.h_max)
    spans = StateSpans(scene.components, m)  # T and p where the light went (check e)
    spans.update(scene.components, np.arange(m), state.y[:, R])
    features = FeatureTracker(m, lam, opt.diffraction_phase_min)

    active = np.arange(m)
    for _ in range(opt.max_iterations):
        if active.size == 0:
            break
        step = _try_steps(scene, state, active, opt)
        if step.rays.size:
            hit = _land_on_detector(scene, detector, step, ROOT_TOL * opt.path_scale)
            _record_planes(state, step, planes)
            _project_momentum(state, step)

            # step 6: Snell's law / total internal reflection at the surface a step ended on
            at_surface = np.flatnonzero((step.surface >= 0) & ~hit)
            if at_surface.size:
                state.n_curved += _refract(scene, step.end, step.n_end, step.grad_end,
                                           at_surface, step.surface[at_surface],
                                           opt.path_scale, lam)  # fmt: skip
                state.n_sharp += at_surface.size

            # step 7: validity bookkeeping at the new point
            rows, r1 = step.rays, step.end[:, R]
            n_h, g_h, hess = scene.evaluate(r1, hessian=True)
            spans.update(scene.components, rows, r1)
            s_new = state.s[rows] + step.length
            state.max_eta[rows] = np.maximum(state.max_eta[rows], slow_variation(n_h, g_h, lam))
            features.update(rows, g_h, hess, step.end[:, P] / step.n_end[:, None], step.length,
                            s_new, scene.in_components(r1))  # fmt: skip

            state.y[rows], state.n[rows], state.grad[rows] = step.end, step.n_end, step.grad_end
            state.s[rows] = s_new
            state.n_steps[rows] += 1
            outside = np.any((r1 < world_lo) | (r1 > world_hi), axis=1)
            state.status[rows[hit]] = RayStatus.DETECTED
            state.status[rows[~hit & outside]] = RayStatus.EXITED
        active = active[state.status[active] == RayStatus.ACTIVE]
    state.status[active] = RayStatus.MAX_ITERATIONS

    n_checkpoints = len(checkpoint_z)
    fresnel_ratio = features.ratio(state.s)
    flags, crossing = _validity_flags(
        state, rays, checkpoint_z, state.plane_positions[:n_checkpoints], fresnel_ratio, opt
    )
    range_problems, range_bad = spans.problems(scene.components)
    flags[range_bad] |= ValidityFlag.STATE_RANGE

    hits = None
    if detector is not None:
        det = np.flatnonzero(state.status == RayStatus.DETECTED)
        p = state.y[det, P]
        hits = detector.make_hits(
            state.y[det, R], p / np.linalg.norm(p, axis=1, keepdims=True), state.y[det, OPL],
            rays.weights[det], det, flags[det], state.max_eta[det], fresnel_ratio[det],
        )  # fmt: skip

    report = ValidityReport(
        n_rays=m,
        status_counts={st.name: int(np.count_nonzero(state.status == st)) for st in RayStatus},
        max_rel_drift=float(state.max_rel_drift.max(initial=0.0)),
        eta_max=opt.eta_max,
        max_eta=float(state.max_eta.max(initial=0.0)),
        n_slow_variation=int(np.count_nonzero(flags & ValidityFlag.SLOW_VARIATION)),
        max_fresnel_ratio=float(fresnel_ratio.max(initial=0.0)),
        n_diffraction=int(np.count_nonzero(flags & ValidityFlag.DIFFRACTION)),
        crossing=crossing,
        pixel_stats=detector.pixel_statistics(hits) if detector is not None else None,
        scene_notes=list(scene.notes),
        n_sharp_crossings=state.n_sharp,
        n_curved_crossings=state.n_curved,
        noise_max=opt.noise_max,
        state_range_problems=range_problems,
        n_state_range=int(range_bad.sum()),
    )
    if warn and report.problems:
        warnings.warn("; ".join(report.problems), ValidityWarning, stacklevel=2)

    elapsed = time.perf_counter() - t_start
    workflow = _build_workflow(
        scene, rays, detector, opt, checkpoint_z, report, state, elapsed, hits
    )

    return TraceResult(
        status=state.status,
        positions=state.y[:, R].copy(),
        momenta=state.y[:, P].copy(),
        opl=state.y[:, OPL].copy(),
        path_length=state.s,
        weights=rays.weights.copy(),
        n_steps=state.n_steps,
        n_rejected=state.n_rejected,
        max_drift=state.max_drift,
        max_rel_drift=state.max_rel_drift,
        max_eta=state.max_eta,
        fresnel_ratio=fresnel_ratio,
        flags=flags,
        hits=hits,
        checkpoint_z=checkpoint_z,
        checkpoint_positions=state.plane_positions[:n_checkpoints],
        checkpoint_momenta=state.plane_momenta[:n_checkpoints],
        checkpoint_opl=state.plane_opl[:n_checkpoints],
        crossing=crossing,
        report=report,
        options=opt,
        workflow=workflow,
        display_z=display_z,
        display_positions=state.plane_positions[n_checkpoints:],
        display_momenta=state.plane_momenta[n_checkpoints:],
    )


def _validity_flags(state: _Rays, rays, checkpoint_z, checkpoint_positions, fresnel_ratio, opt):
    """Per-ray flags of checks a, b and c, and the crossing analysis (None without
    checkpoints or a structured launch grid)."""
    flags = np.zeros(len(rays), dtype=np.int64)
    flags[state.max_eta > opt.eta_max] |= ValidityFlag.SLOW_VARIATION
    flags[fresnel_ratio > 1.0] |= ValidityFlag.DIFFRACTION
    crossing = None
    if len(checkpoint_z) and rays.grid_index is not None:
        crossing = analyze_crossings(
            rays.grid_index,
            rays.quad_axes,
            rays.origins,
            checkpoint_z,
            checkpoint_positions,
            opt.caustic_tol,
        )
        flags[crossing.ray_crossing] |= ValidityFlag.RAY_CROSSING
        flags[crossing.ray_caustic] |= ValidityFlag.CAUSTIC
    return flags, crossing


def _build_workflow(scene, rays, detector, opt, checkpoint_z, report, state: _Rays, elapsed, hits):
    """Assemble the self-description of this run (see ``grinray.workflow``)."""
    wf = Workflow()
    scene_key = scene.describe(wf, opt.wavelength)

    source = rays.description or Stage(
        key="source", title="Source (custom rays)", model="rays given directly",
        what="A RayBundle built by hand.", params={"rays": str(len(rays))}, kind="input",
    )  # fmt: skip
    source.key = "source"
    wf.add(source)

    counts = {k.lower(): v for k, v in report.status_counts.items() if v}
    steps = state.n_steps
    tracer = Stage(
        key="tracer",
        title="Ray tracer",
        model="Dormand–Prince 5(4) adaptive Runge–Kutta",
        what="Integrates dr/ds = p/n, dp/ds = ∇n, dOPL/ds = n for every ray at once, each "
        "with its own step size. Each step is computed at 5th and 4th order; their "
        "difference estimates the error, which must stay below tol·h/S so that the error "
        "summed over the whole path stays below tol. After every accepted step the drift "
        "of |p| from n is recorded and p is rescaled to |p| = n.",
        params={
            "wavelength λ0": fmt(opt.wavelength, "m"),
            "OPL tolerance (whole path)": fmt(opt.opl_tol, "m"),
            "position tolerance (whole path)": fmt(opt.position_tol, "m"),
            "direction tolerance (whole path)": fmt(opt.momentum_tol),
            "path scale S": fmt(opt.path_scale, "m"),
            "largest step": fmt(opt.h_max, "m"),
            "error control": "per unit step, part of p perpendicular to the ray only",
        },
        assumptions=[
            "geometric optics: light follows rays (checked by a, b, c)",
            "scalar, one wavelength; no scattering or absorption (ray power is constant)",
            "static medium",
        ],
        code="grinray.tracer.trace",
        stats={
            "rays": str(len(rays)),
            "accepted steps per ray": f"{steps.mean():.0f} mean, {steps.max()} max",
            "rejected steps per ray": f"{state.n_rejected.mean():.1f} mean",
            "max |p| drift before repair": fmt(float(state.max_rel_drift.max(initial=0.0))),
            "run time": f"{elapsed:.2f} s",
        },
        kind="numerics",
    )
    wf.add(tracer, after=[scene_key, "source"],
           data=["n, ∇n (and H) at any point", "start positions, directions, power"])  # fmt: skip

    events = Stage(
        key="events",
        title="Events",
        model="sensor crossing, leaving the scene",
        what="Checks each step for events. A step that crosses the sensor plane is shortened "
        "by root-finding (Illinois regula falsi) so the ray lands exactly on it. Rays "
        "leaving the world box stop. Checkpoint "
        "planes record positions by cubic Hermite interpolation without stopping the rays.",
        params={
            "checkpoint planes z": ", ".join(fmt(float(z)) for z in checkpoint_z) or "none",
        },
        code="grinray.tracer.trace",
        stats={"ray fates": ", ".join(f"{v} {k}" for k, v in counts.items())},
        kind="numerics",
    )
    wf.add(events, after="tracer", data="ray states after each step")

    last = "events"
    if detector is not None:
        sensor = detector.describe()
        sensor.stats = {"hits": str(len(hits)), "hits inside the pixel area":
                        str(int(hits.on_sensor.sum()))}  # fmt: skip
        wf.add(sensor, after="events", data="rays crossing the plane")
        image = Stage(
            key="image",
            title="Image",
            model="power per pixel = Σ ray weights",
            what="Bins the raw hits into pixels by adding up each ray's power. This is ray "
            "density, not a wave calculation: no interference, no diffraction blur.",
            code="grinray.detector.Detector.image",
            stats={} if report.pixel_stats is None else {
                "lit pixels": str(report.pixel_stats.lit_pixels),
                "rays per lit pixel": f"{report.pixel_stats.mean_rays_per_lit_pixel:.1f}",
            },
            kind="output",
        )  # fmt: skip
        wf.add(image, after="sensor", data="raw hits (position, direction, OPL, power)")
        last = "image"

    checks = Stage(
        key="checks",
        title="Validity checks",
        model="(a) slow variation (b) diffraction (c) crossings (d) noise (e) T and p ranges",
        what="Measures along every ray whether the assumptions above hold and flags the "
        "rays where they do not.",
        params={
            "(a) η limit": fmt(opt.eta_max),
            "(b) min phase for a feature": fmt(opt.diffraction_phase_min, "rad"),
            "(c) caustic area fraction": fmt(opt.caustic_tol),
            "(c) crossing check": "on" if report.crossing is not None else
            "off (needs checkpoints and a structured source)",
            "(d) noise limit": fmt(opt.noise_max),
            "(e) T and p ranges": "per ray and component, at accepted step ends",
        },
        code="grinray.validity",
        stats={
            "max η": fmt(report.max_eta),
            "max distance / Fresnel distance": fmt(report.max_fresnel_ratio),
            "(e) T and p ranges": "; ".join(report.state_range_problems)
            or "within every stated range",
            "verdict": "; ".join(report.problems) or "all checks passed",
        },
        warnings=list(report.problems),
        kind="check",
    )  # fmt: skip
    wf.add(checks, after=["tracer", last], data=["η, feature integrals, checkpoints",
           "rays per pixel" if detector is not None else ""])  # fmt: skip
    return wf
