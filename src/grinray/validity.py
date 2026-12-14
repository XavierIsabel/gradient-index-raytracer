"""Validity checks: where the ray model itself stops being trustworthy.

Every trace computes, per ray:

a. Slow variation. eta = (lambda0 / n) * |grad n| / n is the relative change
   of n over one wavelength. Geometric optics needs eta << 1; rays with
   max eta > ``eta_max`` are flagged SLOW_VARIATION.
b. Diffraction (heuristic). Each stretch of non-uniform gridded medium a
   ray crosses is a "feature". Its transverse size is w = |G| / ||Hs||, with
   G = int grad_perp(n) ds and Hs = int P H P ds accumulated along the ray
   over the feature (grad_perp, P: components perpendicular to the ray; ||.||
   the spectral norm), i.e. the spec's |grad n transverse| / ||Hessian||
   applied to the phase screen the feature imprints. A feature counts if the
   phase it imprints across its width, 2 pi |G| w / lambda0, exceeds
   ``diffraction_phase_min``. Its Fresnel distance is F = w^2 / lambda0. If
   the ray travels farther than F after the most restrictive such feature,
   diffraction from it cannot be neglected: flag DIFFRACTION. Lenses are
   covered separately by their diffraction spot lambda0 / (2 NA).
c. Ray crossing / caustics. Rays launched on a structured grid are sampled
   at checkpoint planes z = const. For every quad of neighbouring rays, the
   affine map J between its shapes on consecutive planes is formed (from the
   quad diagonals). det J < 0 (the signed area changed sign: one transverse
   axis flipped) or trace J < 0 with det J > 0 (both axes flipped, as at a
   point focus, where the signed area keeps its sign) means the rays crossed
   in between -> RAY_CROSSING. A signed area below ``caustic_tol`` times its
   first value means a caustic -> CAUSTIC. Near foci and caustics, ray
   intensities (and later, phases) are unreliable.
d. Ray-count noise: rays per detector pixel and 1/sqrt(count), see
   ``Detector.pixel_statistics``.
e. T and p ranges. At every accepted step end inside a component, its T and p
   fields are evaluated and their min and max kept per ray and component
   (``grinray.ranges.StateSpans``). A ray whose span leaves a stated T or p range of
   one of the component's formulas (K, rho, direct n) -> STATE_RANGE.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntFlag

import numpy as np

UNIFORM_GRAD_TOL = 1e-9  # 1/m: below this |∇n| (and the Hessian below the next) the
UNIFORM_HESSIAN_TOL = 1e-6  # 1/m²: medium counts as uniform and closes a feature (check b)
DEGENERATE_AREA = 1e-9  # launch quads smaller than this × the largest have no area (check c)


class ValidityFlag(IntFlag):
    """Per-ray bits: which checks the ray failed."""

    NONE = 0
    SLOW_VARIATION = 1
    DIFFRACTION = 2
    RAY_CROSSING = 4
    CAUSTIC = 8
    STATE_RANGE = 16  # T or p left a stated range of an expression where the ray went
    DIFFRACTION_LIMIT = 32  # check (f): image detail finer than diffraction at the sensor


def slow_variation(n, grad, wavelength):
    """eta = (lambda0 / n) |grad n| / n at each point."""
    return wavelength * np.linalg.norm(grad, axis=-1) / n**2


class FeatureTracker:
    """Per-ray bookkeeping for the diffraction heuristic (check b).

    While a ray is inside non-uniform medium it accumulates the transverse
    gradient G = int grad_perp(n) ds and the transverse Hessian
    Hs = int P H P ds (P projects perpendicular to the ray). These are the
    transverse gradient and curvature of the optical path the feature adds,
    i.e. of the phase screen the ray model effectively sees. When the ray
    reaches uniform medium the feature is closed and its transverse size is
    w = |G| / ||Hs||, its Fresnel distance w^2 / lambda0, and the phase it
    imprints across its width 2 pi |G| w / lambda0.

    Integrating matters: a thin planar ramp crossed obliquely has a huge
    local |grad_perp n| / ||H|| ratio, but its integrated curvature is zero
    (it only refracts), so it is correctly not treated as a small feature.

    All components are tracked. A smooth quadratic index profile (a GRIN
    rod) imprints a lens-like phase for which |G| / ||Hs|| is the distance
    from the phase vertex rather than a feature size, so rays near such an
    axis can be flagged by this check although nothing small is there.
    """

    def __init__(self, m: int, wavelength: float, phase_min: float):
        self.wavelength = wavelength
        self.phase_min = phase_min
        self.g_acc = np.zeros((m, 3))
        self.h_acc = np.zeros((m, 3, 3))
        self.open = np.zeros(m, dtype=bool)
        self.f_min = np.full(m, np.inf)  # smallest Fresnel distance of a significant feature
        self.s_feature = np.zeros(m)  # arc length where that feature ended

    def update(self, idx, grad, hess, direction, ds, s_now, tracked):
        """Accumulate one accepted step for rays ``idx``; close finished features.

        ``tracked`` marks points inside components. Only those can form
        features; in the ambient medium a feature is closed.
        """
        d = direction
        proj = np.eye(3) - d[:, :, None] * d[:, None, :]
        g_perp = np.einsum("mij,mj->mi", proj, grad)
        h_perp = proj @ hess @ proj
        uniform = (np.linalg.norm(grad, axis=1) < UNIFORM_GRAD_TOL) & (
            np.abs(hess).max(axis=(1, 2)) < UNIFORM_HESSIAN_TOL
        )
        uniform |= ~tracked
        inside = ~uniform
        sel = idx[inside]
        self.g_acc[sel] += g_perp[inside] * ds[inside, None]
        self.h_acc[sel] += h_perp[inside] * ds[inside, None, None]
        self.open[sel] = True
        closing = idx[uniform & self.open[idx]]
        self.close(closing, s_now[uniform & self.open[idx]])

    def close(self, idx, s_now):
        """End the open features of rays ``idx`` and keep the most restrictive one."""
        if idx.size == 0:
            return
        g = np.linalg.norm(self.g_acc[idx], axis=1)
        h = np.abs(np.linalg.eigvalsh(self.h_acc[idx])).max(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(h > 0, g / h, np.inf)
            phase = 2.0 * np.pi * g * w / self.wavelength
        significant = (h > 0) & (g > 0) & (phase >= self.phase_min)
        fresnel = np.where(significant, w**2 / self.wavelength, np.inf)
        better = fresnel < self.f_min[idx]
        self.f_min[idx] = np.where(better, fresnel, self.f_min[idx])
        self.s_feature[idx] = np.where(better, s_now, self.s_feature[idx])
        self.g_acc[idx] = 0.0
        self.h_acc[idx] = 0.0
        self.open[idx] = False

    def ratio(self, s_final):
        """Distance travelled after the most restrictive feature / its Fresnel distance."""
        self.close(np.flatnonzero(self.open), s_final[self.open])
        with np.errstate(invalid="ignore"):
            return np.where(np.isfinite(self.f_min), (s_final - self.s_feature) / self.f_min, 0.0)


# --- ray crossing / caustics ---------------------------------------------------


@dataclass
class CrossingRegion:
    """Quads that first crossed between the same two planes."""

    z_from: float
    z_to: float
    n_quads: int
    centroid_xy: np.ndarray


@dataclass
class CrossingAnalysis:
    """Result of the quad signed-area check (validity check c).

    ``plane_z[0]`` is NaN when the launch positions are used as the first
    plane (they need not lie in one z-plane).
    """

    plane_z: np.ndarray
    quad_area: np.ndarray  # (planes, quads), NaN where undefined
    crossing_quads: np.ndarray  # (quads,) bool
    caustic_quads: np.ndarray  # (quads,) bool
    ray_crossing: np.ndarray  # (rays,) bool
    ray_caustic: np.ndarray  # (rays,) bool
    regions: list[CrossingRegion] = field(default_factory=list)

    def __str__(self) -> str:
        n_q = int(np.count_nonzero(np.isfinite(self.quad_area).any(axis=0)))
        lines = [
            (
                f"{int(self.crossing_quads.sum())} of {n_q} ray quads crossed, "
                f"{int(self.caustic_quads.sum())} came near a caustic "
                f"({int(self.ray_crossing.sum())} / {int(self.ray_caustic.sum())} rays flagged)"
            )
        ]
        for reg in self.regions:
            z0 = "launch" if np.isnan(reg.z_from) else f"z={reg.z_from:.4g} m"
            lines.append(
                f"    rays crossed between {z0} and z={reg.z_to:.4g} m: {reg.n_quads} quads, "
                f"centroid (x, y) = ({reg.centroid_xy[0]:.3g}, {reg.centroid_xy[1]:.3g}) m"
            )
        return "\n".join(lines)


def _quad_corners(grid_index, quad_axes, n_rays):
    """(Q, 4) ray ids at the corners of every grid quad along ``quad_axes``, counter-clockwise;
    −1 where the grid has no ray."""
    shape = tuple(int(v) + 1 for v in grid_index.max(axis=0))
    ids = np.full(shape, -1, dtype=np.intp)
    ids[tuple(grid_index.T)] = np.arange(n_rays)
    ids = np.moveaxis(ids, quad_axes, (0, 1))
    ids = ids.reshape(ids.shape[0], ids.shape[1], -1)
    corners = np.stack(
        [ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]], axis=-1
    )  # counter-clockwise in (a, b)
    return corners.reshape(-1, 4)


def _diagonals(xy, corners):
    """Quad diagonals (p2 - p0, p3 - p1) as columns of (Q, 2, 2); NaN if undefined."""
    valid = np.all(corners >= 0, axis=1)
    p = xy[np.where(corners >= 0, corners, 0)]  # (Q, 4, 2)
    d = np.stack([p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]], axis=-1)
    return np.where(valid[:, None, None], d, np.nan)


def analyze_crossings(
    grid_index: np.ndarray,
    quad_axes: tuple[int, int],
    launch_positions: np.ndarray,
    checkpoint_z: np.ndarray,
    checkpoint_positions: np.ndarray,
    caustic_tol: float = 0.01,
) -> CrossingAnalysis:
    """Quad test on the (x, y) positions at successive planes (validity check c).

    ``checkpoint_positions`` has shape (C, M, 3) with NaN where a ray never
    reached a plane. The launch positions serve as an extra first plane for
    quads whose launch area is non-degenerate (e.g. collimated beams, but not
    rays leaving a single point).
    """
    m = len(launch_positions)
    corners = _quad_corners(grid_index, quad_axes, m)
    diags = [_diagonals(launch_positions[:, :2], corners)]
    diags += [_diagonals(cp[:, :2], corners) for cp in checkpoint_positions]
    diags = np.array(diags)  # (P, Q, 2, 2)
    with np.errstate(invalid="ignore"):
        areas = 0.5 * np.linalg.det(diags)  # signed quad area = det(diagonals) / 2
    launch = areas[0]
    scale = np.nanmax(np.abs(launch)) if np.any(np.isfinite(launch)) else 0.0
    degenerate = (
        ~(np.abs(launch) > DEGENERATE_AREA * scale) if scale > 0 else np.ones_like(launch, bool)
    )
    areas[0, degenerate] = np.nan
    plane_z = np.concatenate([[np.nan], np.asarray(checkpoint_z, float)])

    n_q = corners.shape[0]
    ref = np.full(n_q, np.nan)
    prev = np.full((n_q, 2, 2), np.nan)
    prev_area = np.full(n_q, np.nan)
    prev_plane = np.full(n_q, -1)
    crossing = np.zeros(n_q, dtype=bool)
    caustic = np.zeros(n_q, dtype=bool)
    first_interval = np.full((n_q, 2), -1)
    for k in range(len(areas)):
        a, dk = areas[k], diags[k]
        ok = np.isfinite(a)
        has_ref = np.isfinite(ref)
        caustic |= ok & has_ref & (np.abs(a) < caustic_tol * np.abs(ref))
        # affine map J = D_k D_prev^-1: det J = a / prev_area, trace J via adj(D_prev)
        with np.errstate(invalid="ignore", divide="ignore"):
            tr = (
                dk[:, 0, 0] * prev[:, 1, 1] - dk[:, 0, 1] * prev[:, 1, 0]
                - dk[:, 1, 0] * prev[:, 0, 1] + dk[:, 1, 1] * prev[:, 0, 0]
            ) / (2.0 * prev_area)  # fmt: skip
            det = a / prev_area
        both = ok & np.isfinite(prev_area)
        flipped = both & ((det < 0) | (tr < 0))
        new = flipped & ~crossing
        first_interval[new] = np.column_stack([prev_plane[new], np.full(new.sum(), k)])
        crossing |= flipped
        ref = np.where(ok & ~has_ref, a, ref)
        prev = np.where(ok[:, None, None], dk, prev)
        prev_area = np.where(ok, a, prev_area)
        prev_plane = np.where(ok, k, prev_plane)

    ray_crossing = np.zeros(m, dtype=bool)
    ray_caustic = np.zeros(m, dtype=bool)
    ray_crossing[corners[crossing].ravel()] = True
    ray_caustic[corners[caustic].ravel()] = True

    regions = []
    for i0, i1 in sorted({tuple(v) for v in first_interval[crossing]}):
        sel = crossing & (first_interval[:, 0] == i0) & (first_interval[:, 1] == i1)
        cp = checkpoint_positions[i1 - 1]
        centroid = np.nanmean(cp[corners[sel].ravel(), :2], axis=0)
        regions.append(CrossingRegion(plane_z[i0], plane_z[i1], int(sel.sum()), centroid))

    return CrossingAnalysis(plane_z, areas, crossing, caustic, ray_crossing, ray_caustic, regions)


# --- summary --------------------------------------------------------------------


@dataclass
class ValidityReport:
    """Summary of every validity check for one trace."""

    n_rays: int
    status_counts: dict[str, int]
    max_rel_drift: float
    eta_max: float
    max_eta: float
    n_slow_variation: int
    max_fresnel_ratio: float
    n_diffraction: int
    crossing: CrossingAnalysis | None
    pixel_stats: object | None
    scene_notes: list[str]
    noise_max: float = 0.1
    n_sharp_crossings: int = 0  # refractions / reflections at sharp surfaces
    n_curved_crossings: int = 0  # ... on surfaces curved on a scale below 100 λ
    state_range_problems: list[str] = field(default_factory=list)  # (e), one per range left
    n_state_range: int = 0  # rays flagged STATE_RANGE

    def to_dict(self) -> dict:
        """JSON-friendly summary (what saved runs store and the app renders)."""
        c = self.crossing
        st = self.pixel_stats
        return {
            "n_rays": self.n_rays,
            "status_counts": dict(self.status_counts),
            "max_rel_drift": self.max_rel_drift,
            "eta_max": self.eta_max,
            "max_eta": self.max_eta,
            "n_slow_variation": self.n_slow_variation,
            "max_fresnel_ratio": self.max_fresnel_ratio,
            "n_diffraction": self.n_diffraction,
            "crossing": None if c is None else {
                "n_quads": int(np.count_nonzero(np.isfinite(c.quad_area).any(axis=0))),
                "crossing_quads": int(c.crossing_quads.sum()),
                "caustic_quads": int(c.caustic_quads.sum()),
                "crossing_rays": int(c.ray_crossing.sum()),
                "caustic_rays": int(c.ray_caustic.sum()),
                "text": str(c),
            },
            "pixel_stats": None if st is None else {
                "lit_pixels": st.lit_pixels,
                "mean_rays_per_lit_pixel": st.mean_rays_per_lit_pixel,
                "min_rays_per_lit_pixel": st.min_rays_per_lit_pixel,
                "median_relative_noise": st.median_relative_noise,
                "max_relative_noise": st.max_relative_noise,
                "text": str(st),
            },
            "noise_max": self.noise_max,
            "n_sharp_crossings": self.n_sharp_crossings,
            "n_curved_crossings": self.n_curved_crossings,
            "state_range_problems": list(self.state_range_problems),
            "n_state_range": self.n_state_range,
            "scene_notes": list(self.scene_notes),
            "problems": self.problems,
            "text": str(self),
        }  # fmt: skip

    @property
    def problems(self) -> list[str]:
        """One sentence per failed check: the verdict."""
        out = []
        if self.n_slow_variation:
            out.append(
                f"{self.n_slow_variation} rays violate slow variation (eta > {self.eta_max})"
            )
        if self.n_diffraction:
            out.append(f"{self.n_diffraction} rays travel beyond a feature's Fresnel distance")
        if self.crossing is not None and self.crossing.ray_crossing.any():
            out.append(f"{int(self.crossing.ray_crossing.sum())} rays take part in ray crossings")
        if self.crossing is not None and self.crossing.ray_caustic.any():
            out.append(f"{int(self.crossing.ray_caustic.sum())} rays pass near a caustic")
        stats = self.pixel_stats
        if stats is not None and stats.median_relative_noise > self.noise_max:
            out.append(
                f"median ray-count noise {stats.median_relative_noise:.2f} per pixel exceeds "
                f"{self.noise_max}: pixel values are dominated by ray sampling"
            )
        if self.n_curved_crossings:
            out.append(
                f"{self.n_curved_crossings} sharp-surface crossings where the surface is curved "
                "on a scale below 100 wavelengths: Snell's law is not valid there"
            )
        out.extend(self.state_range_problems)
        if self.status_counts.get("FAILED", 0):
            out.append(f"{self.status_counts['FAILED']} rays failed (step size underflow)")
        if self.status_counts.get("MAX_ITERATIONS", 0):
            out.append(f"{self.status_counts['MAX_ITERATIONS']} rays hit the iteration cap")
        return out

    def __str__(self) -> str:
        status = ", ".join(f"{k.lower()}={v}" for k, v in self.status_counts.items() if v)
        lines = [
            f"Rays: {self.n_rays} ({status})",
            f"Max |p| drift before correction: {self.max_rel_drift:.3g} (relative to n)",
            (
                f"[a] slow variation: max eta = {self.max_eta:.3g} (limit {self.eta_max}); "
                f"{self.n_slow_variation} rays flagged"
            ),
            (
                f"[b] diffraction: max distance / Fresnel distance = {self.max_fresnel_ratio:.3g}; "
                f"{self.n_diffraction} rays flagged"
            ),
        ]
        lines.append(
            "[c] crossings: " + (str(self.crossing) if self.crossing is not None else "not run "
                                 "(needs checkpoint planes and a structured ray grid)")
        )  # fmt: skip
        lines.append(
            "[d] ray-count noise: " + (str(self.pixel_stats) if self.pixel_stats else "no detector")
        )
        lines.append(
            f"[e] T and p ranges: {self.n_state_range} rays flagged"
            if self.state_range_problems
            else "[e] T and p ranges: within every stated range"
        )
        lines += [f"Scene: {note}" for note in self.scene_notes]
        problems = self.problems
        lines.append("VERDICT: " + ("; ".join(problems) if problems else "all checks passed"))
        return "\n".join(lines)
