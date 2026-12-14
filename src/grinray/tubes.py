"""Ray tubes: the light between neighbouring rays, deposited exactly into sensor pixels.

Four neighbouring rays of the launch grid enclose a patch of the beam: a tube. On the
sensor the four rays land at four points; the tube's power is spread uniformly over the
quadrilateral they enclose (two triangles, A-B-C and A-C-D). Each pixel receives
power × area(triangle ∩ pixel) / area(quadrilateral), with the overlaps computed exactly:
pixels wholly inside a triangle get their full area, pixels on its edges are clipped
(Sutherland-Hodgman against the pixel box). Pixels hold power (W): a tube shrunk to a
point (a focus) puts all its power into one pixel instead of an infinite irradiance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_CHUNK = 400_000  # triangle-pixel pairs handled at once
_POINT = 1e-12  # quad area (pixel²) below which a tube counts as a point
_MAX_ANGLE = np.deg2rad(175.0)


@dataclass
class TubeStats:
    """How the tubes of one image were deposited."""

    deposited: int
    dropped: int  # a corner ray did not reach the sensor
    distorted: int  # self-intersecting, concave or with a corner angle above 175°
    power_in: float  # power of the tubes whose four rays reached the sensor plane
    power_on_sensor: float  # the part of it that fell on the pixels
    power_dropped: float


def _clip(poly: np.ndarray, n: np.ndarray, axis: int, bound: np.ndarray, below: bool):
    """Clip K polygons (K, V, 2) with n vertices each to x_axis <= bound (``below``) or
    >= bound. Returns (K, V + 1, 2) and the new vertex counts."""
    k, v, _ = poly.shape
    out = np.zeros((k, v + 1, 2))
    m = np.zeros(k, dtype=np.intp)
    rows = np.arange(k)
    sign = 1.0 if below else -1.0
    for i in range(v):
        live = i < n
        a = poly[:, i]
        b = poly[rows, (i + 1) % np.maximum(n, 1)]
        da = sign * (bound - a[:, axis])
        db = sign * (bound - b[:, axis])
        a_in = da >= 0
        keep = live & a_in
        out[rows[keep], m[keep]] = a[keep]
        m += keep
        cross = live & (a_in != (db >= 0))
        t = np.where(cross, da / np.where(cross, da - db, 1.0), 0.0)
        p = a + t[:, None] * (b - a)
        out[rows[cross], m[cross]] = p[cross]
        m += cross
    return out, m


def _area(poly: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Unsigned shoelace area of K polygons (K, V, 2) with n vertices each."""
    idx = np.arange(poly.shape[1])[None, :]
    nxt = np.where(idx + 1 < n[:, None], idx + 1, 0)
    x, y = poly[..., 0], poly[..., 1]
    x2, y2 = np.take_along_axis(x, nxt, 1), np.take_along_axis(y, nxt, 1)
    live = idx < n[:, None]
    return 0.5 * np.abs(np.sum(np.where(live, x * y2 - x2 * y, 0.0), axis=1))


def clip_areas(tri: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Area of each triangle (K, 3, 2) inside its box [x0, x1, y0, y1] (K, 4)."""
    poly, n = np.asarray(tri, float), np.full(len(tri), 3, dtype=np.intp)
    for axis, j, below in ((0, 0, False), (0, 1, True), (1, 2, False), (1, 3, True)):
        poly, n = _clip(poly, n, axis, boxes[:, j], below)
    return _area(poly, n)


def _signed(t: np.ndarray) -> np.ndarray:
    """Signed area of triangles (T, 3, 2)."""
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    return 0.5 * (
        (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    )


def _distorted(q: np.ndarray) -> np.ndarray:
    """Quads (T, 4, 2) that are self-intersecting (both diagonal splits disagree in
    orientation), concave, or have an interior angle above 175°."""
    s_abc, s_cda = _signed(q[:, [0, 1, 2]]), _signed(q[:, [2, 3, 0]])
    s_bcd, s_dab = _signed(q[:, [1, 2, 3]]), _signed(q[:, [3, 0, 1]])
    bow = (np.sign(s_abc) != np.sign(s_cda)) & (np.sign(s_bcd) != np.sign(s_dab))
    orient = np.sign(s_abc + s_cda)[:, None]
    e1 = q - np.roll(q, 1, axis=1)  # into each corner
    e2 = np.roll(q, -1, axis=1) - q  # out of it
    cross = (e1[..., 0] * e2[..., 1] - e1[..., 1] * e2[..., 0]) * orient
    dot = (e1 * e2).sum(axis=-1)
    interior = np.pi - np.arctan2(cross, dot)
    return bow | (interior > _MAX_ANGLE).any(axis=1)


def _rasterise(img: np.ndarray, tri: np.ndarray, w: np.ndarray) -> None:
    """Add w × (fraction of each triangle in each pixel) to img; tri in pixel units."""
    n_v, n_u = img.shape
    area = np.abs(_signed(tri))
    ok = (area > 0) & (w != 0)
    tri, w, area = tri[ok], w[ok], area[ok]
    if not len(tri):
        return
    lo = np.floor(tri.min(axis=1)).astype(np.int64)
    hi = np.ceil(tri.max(axis=1)).astype(np.int64)
    x0, x1 = np.clip(lo[:, 0], 0, n_u), np.clip(hi[:, 0], 0, n_u)
    y0, y1 = np.clip(lo[:, 1], 0, n_v), np.clip(hi[:, 1], 0, n_v)
    nx, ny = np.maximum(x1 - x0, 0), np.maximum(y1 - y0, 0)
    count = nx * ny
    keep = count > 0
    tri, w, area, x0, y0, nx, count = (
        tri[keep],
        w[keep],
        area[keep],
        x0[keep],
        y0[keep],
        nx[keep],
        count[keep],
    )
    # edges oriented so that the inside is on the left
    orient = np.sign(_signed(tri))[:, None]
    starts = np.concatenate([[0], np.cumsum(count)])
    total = int(starts[-1])
    for s in range(0, total, _CHUNK):
        e = min(s + _CHUNK, total)
        pair = np.arange(s, e)
        t = np.searchsorted(starts, pair, side="right") - 1
        k = pair - starts[t]
        ix = x0[t] + k % nx[t]
        iy = y0[t] + k // nx[t]
        tt = tri[t]
        # pixel corners against the three edges: all inside -> whole pixel, all outside
        # one edge -> nothing, else clip
        corners = np.stack([np.stack([ix, iy], -1), np.stack([ix + 1, iy], -1),
                            np.stack([ix + 1, iy + 1], -1), np.stack([ix, iy + 1], -1)], 1).astype(float)  # fmt: skip
        full = np.ones(len(t), dtype=bool)
        empty = np.zeros(len(t), dtype=bool)
        for j in range(3):
            a, b = tt[:, j], tt[:, (j + 1) % 3]
            side = ((b[:, None, 0] - a[:, None, 0]) * (corners[..., 1] - a[:, None, 1])
                    - (b[:, None, 1] - a[:, None, 1]) * (corners[..., 0] - a[:, None, 0])) * orient[t]  # fmt: skip
            full &= (side >= 0).all(axis=1)
            empty |= (side <= 0).all(axis=1)
        frac = np.where(full, 1.0 / area[t], 0.0)
        part = ~full & ~empty
        if part.any():
            boxes = np.stack([ix[part], ix[part] + 1, iy[part], iy[part] + 1], -1).astype(float)
            frac[part] = clip_areas(tt[part], boxes) / area[t[part]]
        np.add.at(img, (iy, ix), w[t] * frac)


def deposit(uv, corners, power, width, height, pixels, detected):
    """Image (n_v, n_u) of power per pixel from tubes (corners: (T, 4) ray ids, power:
    (T,)); rays not ``detected`` drop their tubes. Returns (image, TubeStats)."""
    n_u, n_v = int(pixels[0]), int(pixels[1])
    img = np.zeros((n_v, n_u))
    corners = np.asarray(corners, dtype=np.intp).reshape(-1, 4)
    power = np.asarray(power, float)
    ok = np.asarray(detected, bool)[corners].all(axis=1) if len(corners) else np.zeros(0, bool)
    stats = TubeStats(int(ok.sum()), int((~ok).sum()), 0, float(power[ok].sum()), 0.0,
                      float(power[~ok].sum()))  # fmt: skip
    if not ok.any():
        return img, stats
    dx, dy = width / n_u, height / n_v
    q = (np.asarray(uv, float)[corners[ok]] + [width / 2, height / 2]) / [dx, dy]
    p = power[ok]
    t1, t2 = q[:, [0, 1, 2]], q[:, [0, 2, 3]]
    a1, a2 = np.abs(_signed(t1)), np.abs(_signed(t2))
    area = a1 + a2
    point = area < _POINT
    stats.distorted = int(_distorted(q[~point]).sum())
    safe = np.where(point, 1.0, area)
    for t, a in ((t1, a1), (t2, a2)):
        _rasterise(img, t[~point], (p * a / safe)[~point])
    c = q[point].mean(axis=1)
    ix, iy = np.floor(c[:, 0]).astype(np.int64), np.floor(c[:, 1]).astype(np.int64)
    on = (ix >= 0) & (ix < n_u) & (iy >= 0) & (iy < n_v)
    np.add.at(img, (iy[on], ix[on]), p[point][on])
    stats.power_on_sensor = float(img.sum())
    return img, stats


def tube_corners(bundle) -> np.ndarray:
    """(T, 4) ray ids of the quads of neighbouring rays (along ``quad_axes``) whose four
    rays all exist; the other grid axes (angles of a spread beam, dots of a background)
    are separate families."""
    from grinray.validity import _quad_corners

    if bundle.grid_index is None or len(bundle) < 4:
        return np.zeros((0, 4), dtype=np.intp)
    shape = bundle.grid_shape
    if any(shape[a] < 2 for a in bundle.quad_axes):
        return np.zeros((0, 4), dtype=np.intp)
    q = _quad_corners(bundle.grid_index, bundle.quad_axes, len(bundle))
    return q[(q >= 0).all(axis=1)]


def ray_families(bundle) -> np.ndarray | None:
    """Per ray, the id of its tube family: its grid indices on the axes other than
    ``quad_axes`` (the angle sample of a spread beam, the dot of a background)."""
    if bundle.grid_index is None:
        return None
    other = [a for a in range(bundle.grid_index.shape[1]) if a not in bundle.quad_axes]
    if not other:
        return np.zeros(len(bundle), dtype=np.intp)
    return np.unique(bundle.grid_index[:, other], axis=0, return_inverse=True)[1].ravel()


def tube_power(weights, corners, families=None) -> np.ndarray:
    """Each ray's weight split evenly among the tubes it is a corner of, summed per tube.

    With ``families`` (per ray, ``ray_families``), each family's tubes are then scaled to
    carry the family's whole weight: rays that are corners of no tube (the tips of a
    cone masked to a circle) would otherwise lose their light. The family's edge is then
    the polygon its tubes cover."""
    weights = np.asarray(weights, float)
    if not len(corners):
        return np.zeros(0)
    count = np.bincount(np.asarray(corners).ravel(), minlength=len(weights))
    share = np.where(count > 0, weights / np.maximum(count, 1), 0.0)
    power = share[corners].sum(axis=1)
    if families is not None:
        fam = families[corners[:, 0]]
        total = np.bincount(families, weights=weights)
        tubed = np.bincount(fam, weights=power, minlength=len(total))
        power = power * np.where(
            tubed[fam] > 0, total[fam] / np.where(tubed[fam] > 0, tubed[fam], 1.0), 0.0
        )
    return power
