"""Ray sources, all launched on structured (deterministic) grids.

Angular grids are square grids in tangent space, (tan theta_x, tan theta_y),
masked to a circular cone. A tangent-space cell subtends a solid angle
proportional to cos^3(theta), so ray weights carry that factor: every source
emits a uniform radiant intensity inside its cone.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from grinray.rays import RayBundle, orthonormal_frame, orthonormal_frames
from grinray.workflow import Stage, fmt

EDGE_TOL = 1e-12  # relative: rays exactly on a cone or aperture edge stay in despite rounding

_SOURCE_ASSUMPTIONS = [
    "rays sampled on a deterministic structured grid (no randomness)",
    "angular samples weighted by cos³θ: uniform radiant intensity inside each cone",
    "one wavelength per line, unpolarised, incoherent power per ray",
]


def _vec(v) -> str:
    return "(" + ", ".join(fmt(float(x)) for x in np.asarray(v, float)) + ")"


def _angular_grid(half_angle: float, n: int):
    """Tangent-space grid inside a cone: (ia, ib, tx, ty, solid-angle weight)."""
    if not 0 <= half_angle < np.pi / 2:
        raise ValueError("cone half-angle must be in [0, pi/2)")
    if half_angle == 0 or n <= 1:
        z = np.zeros(1)
        return z.astype(np.intp), z.astype(np.intp), z, z, np.ones(1)
    t = np.tan(half_angle) * np.linspace(-1.0, 1.0, n)
    ia, ib = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    tx, ty = t[ia], t[ib]
    keep = tx**2 + ty**2 <= np.tan(half_angle) ** 2 * (1 + EDGE_TOL)
    ia, ib, tx, ty = ia[keep], ib[keep], tx[keep], ty[keep]
    cos3 = (1.0 + tx**2 + ty**2) ** -1.5
    return ia, ib, tx, ty, cos3


def _axis_positions(n: int, size: float, corners: bool) -> np.ndarray:
    """Cell centres, or (corners) the n + 1 cell corners; one cell gives its centre."""
    if corners:
        return np.linspace(-size / 2, size / 2, n + 1) if n > 1 else np.zeros(1)
    return ((np.arange(n) + 0.5) / n - 0.5) * size


def _plane_grid(center, axis, width, height, n_u, n_v, up, corners=False):
    u_hat, v_hat, w_hat = orthonormal_frame(np.asarray(axis, float), up)
    su = _axis_positions(n_u, width, corners)
    sv = _axis_positions(n_v, height, corners)
    n_u, n_v = len(su), len(sv)
    iu, iv = np.meshgrid(np.arange(n_u), np.arange(n_v), indexing="ij")
    iu, iv = iu.ravel(), iv.ravel()
    pts = np.asarray(center, float) + su[iu, None] * u_hat + sv[iv, None] * v_hat
    return pts, iu, iv, su[iu], sv[iv], (u_hat, v_hat, w_hat)


def _emit_cones(points, axes, up, half_angle, n_angle, point_weights, point_index):
    """Each point emits the same tangent-space angular grid around its axis."""
    ia, ib, tx, ty, cos3 = _angular_grid(half_angle, n_angle)
    u, v, w = orthonormal_frames(axes, np.asarray(up, float))
    p, a = np.meshgrid(np.arange(len(points)), np.arange(len(ia)), indexing="ij")
    p, a = p.ravel(), a.ravel()
    dirs = tx[a, None] * u[p] + ty[a, None] * v[p] + w[p]
    weights = point_weights[p] * cos3[a] / cos3.sum()
    grid_index = np.column_stack([point_index[p], ia[a], ib[a]])
    return points[p], dirs, weights, grid_index


def collimated_beam(
    center: ArrayLike,
    direction: ArrayLike,
    width: float,
    height: float | None = None,
    n_u: int = 32,
    n_v: int | None = None,
    power: float = 1.0,
    up: ArrayLike | None = None,
    aperture: str = "rect",
    spread: float = 0.0,
    n_spread: int = 5,
) -> RayBundle:
    """Parallel rays at the corners of an ``n_u`` x ``n_v`` grid of cells.

    The cells tile a ``width`` x ``height`` rectangle perpendicular to
    ``direction`` centred on ``center``; an axis with one cell has a single row of
    rays through the centre (a line of rays). ``aperture="circle"`` keeps the cells
    whose four corners lie inside the circle of diameter ``width``. Every cell carries
    the same power, and each ray the share of its cells (¼ per cell it is a corner of),
    so the tubes between neighbouring rays each carry one cell's power. With
    ``spread`` > 0 every point emits an ``n_spread`` x ``n_spread`` angular grid within
    that half-angle.
    """
    height = width if height is None else height
    n_v = n_u if n_v is None else n_v
    pts, iu, iv, su, sv, (u_hat, _v_hat, w_hat) = _plane_grid(
        center, direction, width, height, n_u, n_v, up, corners=True
    )
    if aperture not in ("rect", "circle"):
        raise ValueError(f"aperture must be 'rect' or 'circle', got {aperture!r}")
    cu, cv = int(iu.max()) + 1, int(iv.max()) + 1  # rays per axis
    inside = np.ones((cu, cv), dtype=bool)
    if aperture == "circle":
        inside[iu, iv] = su**2 + sv**2 <= (0.5 * width) ** 2 * (1 + EDGE_TOL)
    if cu > 1 and cv > 1:  # cells between corner rays; kept when all four corners are
        cells = inside[:-1, :-1] & inside[1:, :-1] & inside[1:, 1:] & inside[:-1, 1:]
        share = np.zeros((cu, cv))
        for du in (0, 1):
            for dv in (0, 1):
                share[du : cu - 1 + du, dv : cv - 1 + dv] += cells
        n_cells = int(cells.sum())
        if n_cells == 0:
            raise ValueError("no whole cell fits inside the aperture: use more rays")
        ray_power = share[iu, iv] / 4 * power / n_cells
    else:  # a line of rays: equal power, no cells
        ray_power = np.where(inside[iu, iv], power / int(inside.sum()), 0.0)
        n_cells = 0
    keep = ray_power > 0
    pts, iu, iv = pts[keep], iu[keep], iv[keep]
    point_weights = ray_power[keep]
    axes = np.broadcast_to(w_hat, pts.shape)
    origins, dirs, weights, idx = _emit_cones(
        pts, axes, u_hat, spread, n_spread, point_weights, np.arange(len(pts))
    )
    grid_index = np.column_stack([iu[idx[:, 0]], iv[idx[:, 0]], idx[:, 1], idx[:, 2]])
    stage = Stage(
        key="source",
        title="Source: collimated beam",
        model="parallel rays from a grid of points",
        what="Launches rays from a regular grid of points on a plane perpendicular to the "
        "beam, all pointing the same way (optionally each spread over a small cone). "
        "Power is shared equally, so the beam has uniform brightness.",
        params={
            "centre": _vec(center) + " m",
            "direction": _vec(w_hat),
            "size": f"{fmt(width)} × {fmt(height)} m ({aperture} aperture)",
            "launch points": f"{len(pts)} (rays at the corners of {n_u} × {n_v} cells"
            + (f"; {n_cells} whole cells inside the circle" if aperture == "circle" else "")
            + ")",
            "angular spread": f"{fmt(spread, 'rad')} ({n_spread}×{n_spread} grid)"
            if spread > 0 else "none",
            "rays": str(len(origins)),
            "total power": fmt(power, "W"),
        },
        assumptions=_SOURCE_ASSUMPTIONS,
        code="grinray.sources.collimated_beam",
        kind="input",
    )  # fmt: skip
    return RayBundle(origins, dirs, weights, grid_index, quad_axes=(0, 1), description=stage)


def point_source(
    position: ArrayLike,
    axis: ArrayLike,
    half_angle: float,
    n_angle: int,
    power: float = 1.0,
    up: ArrayLike | None = None,
) -> RayBundle:
    """Rays from one point over a cone, on an ``n_angle`` x ``n_angle`` angular grid."""
    ia, ib, tx, ty, cos3 = _angular_grid(half_angle, n_angle)
    u_hat, v_hat, w_hat = orthonormal_frame(np.asarray(axis, float), up)
    dirs = tx[:, None] * u_hat + ty[:, None] * v_hat + w_hat
    origins = np.broadcast_to(np.asarray(position, float), dirs.shape)
    weights = power * cos3 / cos3.sum()
    stage = Stage(
        key="source",
        title="Source: point",
        model="rays from one point over a cone",
        what="Launches rays from a single point, spread over a cone on a square grid of "
        "directions (masked to a circle).",
        params={
            "position": _vec(position) + " m",
            "axis": _vec(w_hat),
            "cone half-angle": fmt(half_angle, "rad"),
            "angular grid": f"{n_angle} × {n_angle} → {len(dirs)} rays",
            "total power": fmt(power, "W"),
        },
        assumptions=_SOURCE_ASSUMPTIONS,
        code="grinray.sources.point_source",
        kind="input",
    )
    return RayBundle(
        origins, dirs, weights, np.column_stack([ia, ib]), quad_axes=(0, 1), description=stage
    )


def random_dot_pattern(
    n_u: int,
    n_v: int,
    dot_fraction: float = 0.3,
    background: float = 1.0,
    dot: float = 0.0,
    seed: int | None = 0,
) -> np.ndarray:
    """Random dot texture, shape (n_u, n_v): a fraction of cells are dots."""
    rng = np.random.default_rng(seed)
    return np.where(rng.random((n_u, n_v)) < dot_fraction, dot, background)


def background_plane(
    center: ArrayLike,
    normal: ArrayLike,
    width: float,
    height: float,
    pattern: np.ndarray,
    cone_half_angle: float,
    n_cone: int = 5,
    aim_point: ArrayLike | None = None,
    up: ArrayLike | None = None,
    power: float = 1.0,
) -> RayBundle:
    """A textured emitting plane (e.g. a background-oriented-schlieren target).

    ``pattern`` (shape (n_u, n_v)) gives the relative emitted power of each
    cell-centred point. Every point emits an ``n_cone`` x ``n_cone`` angular
    grid within ``cone_half_angle`` around ``normal``, or around the
    direction to ``aim_point`` when given (e.g. the lens centre).
    ``power`` is the total over the whole plane.
    """
    pattern = np.asarray(pattern, dtype=float)
    if np.any(pattern < 0):
        raise ValueError("pattern must be non-negative")
    n_u, n_v = pattern.shape
    pts, iu, iv, _, _, (u_hat, _, w_hat) = _plane_grid(center, normal, width, height, n_u, n_v, up)
    if aim_point is None:
        axes = np.broadcast_to(w_hat, pts.shape)
    else:
        axes = np.asarray(aim_point, float) - pts
    total = pattern.sum()
    point_weights = pattern[iu, iv] * (power / total if total > 0 else 0.0)
    origins, dirs, weights, idx = _emit_cones(
        pts, axes, u_hat, cone_half_angle, n_cone, point_weights, np.arange(len(pts))
    )
    grid_index = np.column_stack([iu[idx[:, 0]], iv[idx[:, 0]], idx[:, 1], idx[:, 2]])
    # Quads join rays from the same background point (the angular axes):
    # those are the families that should stay ordered until the lens.
    stage = Stage(
        key="source",
        title="Source: textured background",
        model="emitting plane, brightness from a pattern",
        what="Every point of a textured plane (e.g. a random dot pattern) emits a small "
        "cone of rays, aimed at a chosen point (the lens). A point's power is proportional "
        "to its pattern value, so dark dots send no light.",
        params={
            "centre": _vec(center) + " m",
            "size": f"{fmt(width)} × {fmt(height)} m",
            "points": f"{n_u} × {n_v} (pattern cells)",
            "cone half-angle": fmt(cone_half_angle, "rad"),
            "rays per point": f"{len(origins) // len(pts)} ({n_cone}×{n_cone} grid, masked)",
            "aimed at": _vec(aim_point) + " m" if aim_point is not None else "plane normal",
            "rays": str(len(origins)),
            "total power": fmt(power, "W"),
        },
        assumptions=_SOURCE_ASSUMPTIONS,
        code="grinray.sources.background_plane",
        kind="input",
    )
    return RayBundle(origins, dirs, weights, grid_index, quad_axes=(2, 3), description=stage)
