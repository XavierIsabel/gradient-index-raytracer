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
components, and a
step taken outside such a region may reach at most one cap-length into it.

After each accepted step the drift | |p| - n(r) | is recorded, then p is
rescaled to |p| = n(r). Also per accepted step, for the validity checks: the
eikonal parameter eta, the diffraction feature integrals, and T and p of the
component a ray is in (min and max per ray and component, ``StateSpans``;
bookkeeping only, it never changes the ray).

Rays stop when they cross the detector plane (located by root-finding on the
step length), leave the world box, or the step size underflows.

Extension points: new surface interactions (sharp refracting interfaces,
reflection) are additional events next to the detector crossing; absorption
and scattering would act on ``weights`` after each accepted step.
"""

from __future__ import annotations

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


class RayStatus(IntEnum):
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
        s = self.path_scale or world_diag
        return TraceOptions(
            wavelength=self.wavelength,
            opl_tol=self.opl_tol if self.opl_tol is not None else self.wavelength / 1000,
            position_tol=(
                self.position_tol if self.position_tol is not None else self.wavelength / 100
            ),
            momentum_tol=self.momentum_tol,
            path_scale=s,
            h_max=self.h_max or s / 20,
            eta_max=self.eta_max,
            diffraction_phase_min=self.diffraction_phase_min,
            caustic_tol=self.caustic_tol,
            noise_max=self.noise_max,
            max_iterations=self.max_iterations,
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


def _rhs(y, n, g):
    """dy/ds for y = (r, p, OPL) given n and grad n at r."""
    return np.column_stack([y[:, 3:6] / n[:, None], g, n])


def _dopri5(scene: Scene, y, k1, h, stage6: bool = False):
    """One DP5(4) step. Returns (y5, error estimate, n and grad n at y5), plus the position
    of stage 6 if ``stage6``.

    Stage 7 is evaluated at y5 itself (FSAL), so n and grad n there come free. Stage 6 also
    sits at the end of the step (c = 1) but is reached from stages 1-5 alone, so it is the
    first point of the step to meet a sharp surface; y5 then weights its slope by 11/84.
    """
    hh = h[:, None]
    ks = [k1]
    n = g = None
    ys = []
    for row in _A[1:]:
        yi = y + hh * sum(a * k for a, k in zip(row, ks) if a != 0.0)
        ys.append(yi)
        n, g, _ = scene.evaluate(yi[:, :3])
        ks.append(_rhs(yi, n, g))
    y5 = yi  # last stage input = 5th-order solution
    err = hh * sum(e * k for e, k in zip(_E, ks) if e != 0.0)
    if stage6:
        return y5, err, n, g, ys[4][:, :3]
    return y5, err, n, g


_ROUNDOFF = 64 * np.finfo(float).eps


def _error_norm(y, err, h, tol_r, tol_p, tol_o):
    """Scaled error of a step (<= 1 accepts).

    Per-unit-step control: each component may err by tol * h (tol already
    divided by the path scale), but never less than a few ulps of the state,
    or the estimate would be pure roundoff. For p only the error
    perpendicular to p is controlled: the parallel part changes |p| alone,
    which the projection |p| -> n(r) after every step removes.
    """
    d = y[:, 3:6] / np.linalg.norm(y[:, 3:6], axis=1, keepdims=True)
    err_p = err[:, 3:6]
    err_p_perp = err_p - (err_p * d).sum(axis=1, keepdims=True) * d
    floor_r = _ROUNDOFF * np.abs(y[:, :3]).max(axis=1)
    floor_p = _ROUNDOFF * np.linalg.norm(y[:, 3:6], axis=1)
    floor_o = _ROUNDOFF * np.abs(y[:, 6])
    return np.maximum.reduce(
        [
            np.abs(err[:, :3]).max(axis=1) / np.maximum(tol_r * h, floor_r),
            np.abs(err_p_perp).max(axis=1) / np.maximum(tol_p * h, floor_p),
            np.abs(err[:, 6]) / np.maximum(tol_o * h, floor_o),
        ]
    )


def _find_crossing(position_after, g, g0, g1, h, tol, max_iter=60):
    """tau in [0, h] with g(r(tau)) = 0 given a sign change g0 -> g1 (Illinois)."""
    a, fa = np.zeros_like(h), g0.astype(float).copy()
    b, fb = h.copy(), g1.astype(float).copy()
    tau = h.copy()
    todo = np.arange(len(h))
    for _ in range(max_iter):
        if todo.size == 0:
            break
        A, B, FA, FB = a[todo], b[todo], fa[todo], fb[todo]
        c = B - FB * (B - A) / (FB - FA)
        fc = g(position_after(todo, c))
        tau[todo] = c
        keep_a = np.sign(fc) == np.sign(FB)
        a[todo] = np.where(keep_a, A, B)
        fa[todo] = np.where(keep_a, 0.5 * FA, FB)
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
    for _ in range(8):
        t2, t3 = th * th, th * th * th
        z = (2 * t3 - 3 * t2 + 1) * z0 + (t3 - 2 * t2 + th) * m0 + (-2 * t3 + 3 * t2) * z1
        z += (t3 - t2) * m1
        dz = (6 * t2 - 6 * th) * z0 + (3 * t2 - 4 * th + 1) * m0 + (-6 * t2 + 6 * th) * z1
        dz += (3 * t2 - 2 * th) * m1
        th = np.clip(th - (z - zc) / np.where(dz != 0, dz, 1.0), 0.0, 1.0)
    t2, t3 = th * th, th * th * th
    h00, h10, h01, h11 = 2 * t3 - 3 * t2 + 1, t3 - 2 * t2 + th, -2 * t3 + 3 * t2, t3 - t2
    hc = h[:, None]
    r = h00[:, None] * y0[:, :3] + h10[:, None] * hc * d0 + h01[:, None] * y1[:, :3]
    r += h11[:, None] * hc * d1
    p = h00[:, None] * y0[:, 3:6] + h10[:, None] * hc * g0 + h01[:, None] * y1[:, 3:6]
    p += h11[:, None] * hc * g1
    opl = h00 * y0[:, 6] + h10 * h * n0 + h01 * y1[:, 6] + h11 * h * n1
    return r, p, opl


def _world_box(scene, rays, detector):
    pts = [rays.origins.min(axis=0), rays.origins.max(axis=0)]
    content = scene.content_bounds()
    if content is not None:
        pts += list(content)
    if detector is not None:
        half = 0.5 * np.hypot(detector.width, detector.height)
        pts += [detector.center - half, detector.center + half]
    lo, hi = np.min(pts, axis=0), np.max(pts, axis=0)
    pad = 0.05 * np.linalg.norm(hi - lo) + 1e-6
    return lo - pad, hi + pad


def _surface_gap(pos, S):
    """Distance (m) by which a ray is nudged across a sharp surface: far above the roundoff
    of the positions and the root finding, far below λ/100."""
    return np.maximum(1e-10 * S, 1e-9 * np.linalg.norm(pos, axis=1) + 1e-12)


def _cut_at_sharp_surfaces(scene, y0, k1, ends, h, tol, S):
    """For every sharp component, rays for which stage 6 or the end point of the step
    (``ends``: both positions) lies on the other side of its surface get the step shortened
    (in place, ``h``) to end a quarter gap before the surface, so that no stage of the step
    sees the jump in n. Returns the component index per ray (−1 if none) and whether the ray
    started inside it."""
    m = len(y0)
    surf = np.full(m, -1)
    was_in = np.zeros(m, dtype=bool)
    best = np.full(m, np.inf)
    for ci, comp in enumerate(scene.components):
        if not comp.sharp:
            continue

        def inside(pts, comp=comp):
            return comp.inside_value(pts - comp.center)[0]

        # depth on the starting side (m, > 0 there) of the more advanced of the two points
        f0 = inside(y0[:, :3])
        side = np.where(f0 > 0, 1.0, -1.0)
        depth1 = np.minimum(side * inside(ends[0]), side * inside(ends[1]))
        c = np.flatnonzero(np.where(f0 > 0, depth1 <= 0, depth1 < 0))  # inside means > 0
        if c.size == 0:
            continue
        y0c, k1c, sc = y0[c], k1[c], side[c]

        def depth_after(sel, t, y0c=y0c, k1c=k1c, sc=sc):
            r5, _, _, _, r6 = _dopri5(scene, y0c[sel], k1c[sel], t, stage6=True)
            return np.minimum(sc[sel] * inside(r6), sc[sel] * inside(r5[:, :3]))

        d0 = sc * f0[c]
        d1 = depth_after(np.arange(c.size), h[c])
        tau = _find_crossing(depth_after, lambda d: d, d0, d1, h[c], tol)
        # back off to a quarter gap before the surface (inside_value is in metres), beyond
        # the rounding of the stages and the root: a step containing the jump in n is
        # rejected, or accepted with the far side's n, which rescales the tangential p
        margin = _surface_gap(y0c[:, :3], S) / 4
        for k in range(60):
            short = (depth_after(np.arange(c.size), tau) < margin) & (tau > 0)
            if not short.any():
                break
            tau = np.where(short, np.maximum(tau - margin * 2.0**k, 0.0), tau)
        better = tau < best[c]
        sel = c[better]
        best[sel], surf[sel], was_in[sel] = tau[better], ci, f0[sel] > 0
    cut = surf >= 0
    h[cut] = best[cut]
    return surf, was_in


def _refract(scene, y, n, g, rows, comps, was_in, S, lam) -> int:
    """Apply Snell's law (tangential p conserved) or total internal reflection to the rays
    ``rows`` sitting on the surface of sharp component ``comps``; nudge them to the side they
    continue on and re-evaluate n, ∇n there. Returns the number of crossings on surfaces
    curved on a scale below 100 λ (where Snell's law does not hold)."""
    curved = 0
    for ci in np.unique(comps):
        comp = scene.components[ci]
        r = rows[comps == ci]
        inside0 = was_in[comps == ci]
        pos, p = y[r, :3], y[r, 3:6]
        u = pos - comp.center
        _, normal = comp.inside_value(u)
        nhat = normal / np.linalg.norm(normal, axis=1, keepdims=True)  # points inside
        pn = np.einsum("ij,ij->i", p, nhat)
        # nudge well beyond the root-finding precision, then read n on the other side from
        # the scene (touching components: the next one's index, not ambient)
        eps = _surface_gap(pos, S)
        across = pos + (eps * np.sign(pn))[:, None] * nhat
        n2 = scene.evaluate(across)[0]
        del inside0  # the side is known from the direction of travel
        pt = p - pn[:, None] * nhat
        disc = n2**2 - np.einsum("ij,ij->i", pt, pt)
        through = disc >= 0
        new_p = np.where(through[:, None], pt + (np.sign(pn) * np.sqrt(np.maximum(disc, 0)))[:, None]
                         * nhat, p - 2 * pn[:, None] * nhat)  # fmt: skip
        side = np.where(through, np.sign(pn), -np.sign(pn))  # along +nhat = into the component
        new_pos = pos + (eps * side)[:, None] * nhat
        n_new, g_new, _ = scene.evaluate(new_pos)
        y[r, :3] = new_pos
        y[r, 3:6] = new_p * (n_new / np.linalg.norm(new_p, axis=1))[:, None]
        n[r], g[r] = n_new, g_new
        kappa = comp.surface_curvature(u)
        curved += int(np.count_nonzero(kappa * 100 * lam > 1))
    return curved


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
    lo_w, hi_w = _world_box(scene, rays, detector)
    opt = (options or TraceOptions()).resolved(float(np.linalg.norm(hi_w - lo_w)))
    lam, S = opt.wavelength, opt.path_scale
    tol_r, tol_p, tol_o = opt.position_tol / S, opt.momentum_tol / S, opt.opl_tol / S
    h_min = 1e-13 * S
    root_tol = 1e-13 * S
    cps = np.sort(np.asarray(checkpoints if checkpoints is not None else [], dtype=float))
    disp = np.sort(np.asarray(display_planes if display_planes is not None else [], dtype=float))
    planes = np.concatenate([cps, disp])  # recorded alike; only cps feed the crossing check

    m = len(rays)
    y = np.zeros((m, 7))
    y[:, :3] = rays.origins
    n_cur, g_cur, _ = scene.evaluate(y[:, :3])
    y[:, 3:6] = n_cur[:, None] * rays.directions
    spans = StateSpans(scene.components, m)  # T and p where the light went (check e)
    spans.update(scene.components, np.arange(m), y[:, :3])
    s = np.zeros(m)
    h_next = np.minimum(opt.h_max, scene.step_cap(y[:, :3], rays.directions))
    status = np.full(m, RayStatus.ACTIVE, dtype=np.int8)
    n_steps = np.zeros(m, dtype=np.int64)
    n_rej = np.zeros(m, dtype=np.int64)
    max_drift = np.zeros(m)
    max_rel_drift = np.zeros(m)
    max_eta = np.zeros(m)
    features = FeatureTracker(m, lam, opt.diffraction_phase_min)
    n_sharp = n_curved = 0  # sharp-surface crossings, and those on surfaces curved at ~λ
    cp_pos = np.full((len(planes), m, 3), np.nan)
    cp_mom = np.full((len(planes), m, 3), np.nan)
    cp_opl = np.full((len(planes), m), np.nan)

    active = np.flatnonzero(status == RayStatus.ACTIVE)

    for _ in range(opt.max_iterations):
        if active.size == 0:
            break
        ya, na, ga = y[active], n_cur[active], g_cur[active]
        d_a = ya[:, 3:6] / na[:, None]
        h = np.minimum(np.minimum(h_next[active], scene.step_cap(ya[:, :3], d_a)), opt.h_max)
        k1 = _rhs(ya, na, ga)
        y1, err, n1, g1, r6 = _dopri5(scene, ya, k1, h, stage6=True)
        h_trial = h.copy()
        # a step across a sharp surface is cut at the surface before the error control
        # judges it (a jump in n inside the step would make every such step fail)
        surf_a, was_in_a = _cut_at_sharp_surfaces(scene, ya, k1, (r6, y1[:, :3]), h, root_tol, S)
        cut = np.flatnonzero(surf_a >= 0)
        if cut.size:
            y1[cut], err[cut], n1[cut], g1[cut] = _dopri5(scene, ya[cut], k1[cut], h[cut])

        e = _error_norm(ya, err, h, tol_r, tol_p, tol_o)
        e[h == 0] = 0.0  # a step cut to length 0 is exact (the norm would be 0/0 at s = 0)
        with np.errstate(divide="ignore"):
            factor = np.clip(0.9 * e**-0.25, 0.2, 2.0)
        acc = e <= 1.0
        # after an accepted cut step, go on with the trial length: the cut one can be tiny (or 0,
        # when the ray starts closer to the surface than the cut margin: it would stall there)
        grow = acc & (surf_a >= 0)
        h_next[active] = np.where(grow, np.maximum(h * factor, h_trial), h * factor)

        rejected = active[~acc]
        n_rej[rejected] += 1
        failed = rejected[h_next[rejected] < h_min]
        status[failed] = RayStatus.FAILED

        idx = active[acc]
        if idx.size:
            y0, k1a, h = ya[acc], k1[acc], h[acc]
            y1, n1, g1 = y1[acc], n1[acc], g1[acc]
            n0 = na[acc]

            # steps that were cut at a sharp surface end on it; refraction is applied below
            surf, was_in = surf_a[acc], was_in_a[acc]
            at_surf = np.flatnonzero(surf >= 0)

            # detector crossing: shorten the step to land on the plane
            hit = np.zeros(idx.size, dtype=bool)
            if detector is not None:
                s0 = detector.signed_distance(y0[:, :3])
                s1 = detector.signed_distance(y1[:, :3])
                c = np.flatnonzero((s0 * s1 < 0) | ((s1 == 0) & (s0 != 0)))
                if c.size:
                    y0c, k1c = y0[c], k1a[c]

                    def position_after(sel, t, y0c=y0c, k1c=k1c):
                        return _dopri5(scene, y0c[sel], k1c[sel], t)[0][:, :3]

                    tau = _find_crossing(
                        position_after, detector.signed_distance, s0[c], s1[c], h[c], root_tol
                    )
                    y1[c], _, n1[c], g1[c] = _dopri5(scene, y0[c], k1a[c], tau)
                    h[c] = tau
                    hit[c] = True

            # checkpoint planes (interpolated, first crossing only)
            for j, zc in enumerate(planes):
                crossed = (y0[:, 2] - zc) * (y1[:, 2] - zc) <= 0
                crossed &= (y0[:, 2] != y1[:, 2]) & np.isnan(cp_opl[j, idx])
                if crossed.any():
                    sel = np.flatnonzero(crossed)
                    r_c, p_c, o_c = _hermite_plane_crossing(
                        y0[sel], y1[sel], y0[sel, 3:6] / n0[sel, None],
                        y1[sel, 3:6] / n1[sel, None], n0[sel], n1[sel],
                        k1a[sel, 3:6], g1[sel], h[sel], zc,
                    )  # fmt: skip
                    cp_pos[j, idx[sel]] = r_c
                    cp_mom[j, idx[sel]] = p_c
                    cp_opl[j, idx[sel]] = o_c

            # |p| = n(r): record drift, then project
            p_norm = np.linalg.norm(y1[:, 3:6], axis=1)
            drift = np.abs(p_norm - n1)
            max_drift[idx] = np.maximum(max_drift[idx], drift)
            max_rel_drift[idx] = np.maximum(max_rel_drift[idx], drift / n1)
            y1[:, 3:6] *= (n1 / p_norm)[:, None]

            # Snell's law / total internal reflection at the sharp surface a step ended on
            refr = at_surf[~hit[at_surf]]
            if refr.size:
                n_curved += _refract(scene, y1, n1, g1, refr, surf[refr], was_in[refr], S, lam)
                n_sharp += refr.size

            # validity diagnostics at the new point
            n_h, g_h, hess = scene.evaluate(y1[:, :3], hessian=True)
            spans.update(scene.components, idx, y1[:, :3])
            s_new = s[idx] + h
            max_eta[idx] = np.maximum(max_eta[idx], slow_variation(n_h, g_h, lam))
            features.update(
                idx, g_h, hess, y1[:, 3:6] / n1[:, None], h, s_new, scene.in_components(y1[:, :3])
            )

            y[idx], n_cur[idx], g_cur[idx], s[idx] = y1, n1, g1, s_new
            n_steps[idx] += 1

            r1 = y1[:, :3]
            outside = np.any((r1 < lo_w) | (r1 > hi_w), axis=1)
            status[idx[hit]] = RayStatus.DETECTED
            status[idx[~hit & outside]] = RayStatus.EXITED

        active = active[status[active] == RayStatus.ACTIVE]
    status[active] = RayStatus.MAX_ITERATIONS

    nc = len(cps)
    disp_pos, disp_mom = cp_pos[nc:], cp_mom[nc:]
    cp_pos, cp_mom, cp_opl = cp_pos[:nc], cp_mom[:nc], cp_opl[:nc]

    # --- validity flags ------------------------------------------------------
    fresnel_ratio = features.ratio(s)
    flags = np.zeros(m, dtype=np.int64)
    flags[max_eta > opt.eta_max] |= ValidityFlag.SLOW_VARIATION
    flags[fresnel_ratio > 1.0] |= ValidityFlag.DIFFRACTION
    crossing = None
    if len(cps) and rays.grid_index is not None:
        crossing = analyze_crossings(
            rays.grid_index, rays.quad_axes, rays.origins, cps, cp_pos, opt.caustic_tol
        )
        flags[crossing.ray_crossing] |= ValidityFlag.RAY_CROSSING
        flags[crossing.ray_caustic] |= ValidityFlag.CAUSTIC
    range_problems, range_bad = spans.problems(scene.components)
    flags[range_bad] |= ValidityFlag.STATE_RANGE

    hits = None
    if detector is not None:
        det = np.flatnonzero(status == RayStatus.DETECTED)
        p = y[det, 3:6]
        hits = detector.make_hits(
            y[det, :3], p / np.linalg.norm(p, axis=1, keepdims=True), y[det, 6],
            rays.weights[det], det, flags[det], max_eta[det], fresnel_ratio[det],
        )  # fmt: skip

    report = ValidityReport(
        n_rays=m,
        status_counts={st.name: int(np.count_nonzero(status == st)) for st in RayStatus},
        max_rel_drift=float(max_rel_drift.max(initial=0.0)),
        eta_max=opt.eta_max,
        max_eta=float(max_eta.max(initial=0.0)),
        n_slow_variation=int(np.count_nonzero(flags & ValidityFlag.SLOW_VARIATION)),
        max_fresnel_ratio=float(fresnel_ratio.max(initial=0.0)),
        n_diffraction=int(np.count_nonzero(flags & ValidityFlag.DIFFRACTION)),
        crossing=crossing,
        pixel_stats=detector.pixel_statistics(hits) if detector is not None else None,
        lens_notes=[],
        scene_notes=list(scene.notes),
        n_sharp_crossings=n_sharp,
        n_curved_crossings=n_curved,
        noise_max=opt.noise_max,
        state_range_problems=range_problems,
        n_state_range=int(range_bad.sum()),
    )
    if warn and report.problems:
        warnings.warn("; ".join(report.problems), ValidityWarning, stacklevel=2)

    elapsed = time.perf_counter() - t_start
    workflow = _build_workflow(
        scene, rays, detector, opt, cps, report, n_steps, n_rej, max_rel_drift, elapsed, hits
    )

    return TraceResult(
        status=status,
        positions=y[:, :3].copy(),
        momenta=y[:, 3:6].copy(),
        opl=y[:, 6].copy(),
        path_length=s,
        weights=rays.weights.copy(),
        n_steps=n_steps,
        n_rejected=n_rej,
        max_drift=max_drift,
        max_rel_drift=max_rel_drift,
        max_eta=max_eta,
        fresnel_ratio=fresnel_ratio,
        flags=flags,
        hits=hits,
        checkpoint_z=cps,
        checkpoint_positions=cp_pos,
        checkpoint_momenta=cp_mom,
        checkpoint_opl=cp_opl,
        crossing=crossing,
        report=report,
        options=opt,
        workflow=workflow,
        display_z=disp,
        display_positions=disp_pos,
        display_momenta=disp_mom,
    )


def _build_workflow(scene, rays, detector, opt, cps, report, n_steps, n_rej, drift, elapsed, hits):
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
            "accepted steps per ray": f"{n_steps.mean():.0f} mean, {n_steps.max()} max",
            "rejected steps per ray": f"{n_rej.mean():.1f} mean",
            "max |p| drift before repair": fmt(float(drift.max(initial=0.0))),
            "run time": f"{elapsed:.2f} s",
        },
        kind="numerics",
    )
    wf.add(tracer, after=[scene_key, "source"], data="")
    wf.edges[-2] = (scene_key, "tracer", "n, ∇n (and H) at any point")
    wf.edges[-1] = ("source", "tracer", "start positions, directions, power")

    events = Stage(
        key="events",
        title="Events",
        model="sensor crossing, leaving the scene",
        what="Checks each step for events. A step that crosses the sensor plane is shortened "
        "by root-finding (Illinois regula falsi) so the ray lands exactly on it. Rays "
        "leaving the world box stop. Checkpoint "
        "planes record positions by cubic Hermite interpolation without stopping the rays.",
        params={
            "checkpoint planes z": ", ".join(fmt(float(z)) for z in cps) or "none",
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
    wf.add(checks, after=["tracer", last], data="")
    wf.edges[-2] = ("tracer", "checks", "η, feature integrals, checkpoints")
    wf.edges[-1] = (last, "checks", "rays per pixel" if detector is not None else "")
    return wf
