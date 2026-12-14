"""What the editor draws: n − n_amb on slices and a coarse volume.

The coarse preview arrays are float32 samples at node positions
``np.linspace(lo, hi, count)`` per axis; image arrays are row = vertical axis (x for the
side view, y for the cross-section), column = horizontal axis (z, respectively x).
``pixel_slice`` instead samples the centres of the pixels of an image over a given
window, so the editor can draw it 1:1 on its canvas.
"""

from __future__ import annotations

import base64

import numpy as np

from grinray.build import Built
from grinray.scene import Scene

MARGIN = 0.10
MIN_SPAN = 1e-3
MAX_PIXELS = 1_500_000
PLANES = {"xz": (2, 0, 1), "xy": (0, 1, 2)}  # plane -> axes (horizontal, vertical, cut)


def extent(built: Built) -> tuple[np.ndarray, np.ndarray]:
    """Box around components, launch points and the sensor, with a 10 % margin."""
    pts = [built.rays.origins.min(axis=0), built.rays.origins.max(axis=0)]
    det = built.detector
    half = 0.5 * max(det.width, det.height)
    pts += [det.center - half, det.center + half]
    for c in built.scene.components:
        pts += [c.lo, c.hi]
    pts += [s.center for s in built.stops]
    lo, hi = np.min(pts, axis=0), np.max(pts, axis=0)
    span = np.maximum(hi - lo, MIN_SPAN)
    mid = 0.5 * (lo + hi)
    return mid - span * (0.5 + MARGIN), mid + span * (0.5 + MARGIN)


QUANTITIES = ("n", "T", "p")


def _delta(scene: Scene, pts: np.ndarray, quantity: str = "n") -> np.ndarray:
    """n - n_amb, T - T_amb or p - p_amb (T and p are not blended over face ramps)."""
    if quantity == "n":
        return (scene.evaluate(pts)[0] - scene.n_ambient).astype(np.float32)
    T, p = scene.state(pts)
    v = T - scene.T_ambient if quantity == "T" else p - scene.p_ambient
    return v.astype(np.float32)


def reference(scene: Scene, quantity: str) -> float:
    return float({"n": scene.n_ambient, "T": scene.T_ambient, "p": scene.p_ambient}[quantity])


def side_slice(scene, lo, hi, y_cut, nz=512, nx=256, quantity="n") -> np.ndarray:
    z = np.linspace(lo[2], hi[2], nz)
    x = np.linspace(lo[0], hi[0], nx)
    xx, zz = np.meshgrid(x, z, indexing="ij")
    pts = np.stack([xx, np.full_like(xx, y_cut), zz], -1).reshape(-1, 3)
    return _delta(scene, pts, quantity).reshape(nx, nz)


def xy_slice(scene, lo, hi, z, n=256, quantity="n") -> np.ndarray:
    x = np.linspace(lo[0], hi[0], n)
    y = np.linspace(lo[1], hi[1], n)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    pts = np.stack([xx, yy, np.full_like(xx, z)], -1).reshape(-1, 3)
    return _delta(scene, pts, quantity).reshape(n, n)


def pixel_slice(
    scene, plane: str, cut: float, window, nh: int, nv: int, quantity: str = "n"
) -> np.ndarray:
    """n − n_amb at the pixel centres of an nh × nv image over window = (h0, h1, v0, v1).

    plane "xz" = side view (h = z, v = x, at y = cut), "xy" = cross-section (h = x,
    v = y, at z = cut). Row 0 is v0 (the bottom). Larger requests than MAX_PIXELS are
    scaled down, keeping the aspect ratio."""
    ah, av, ac = PLANES[plane]
    nh, nv = max(1, int(nh)), max(1, int(nv))
    if nh * nv > MAX_PIXELS:
        k = np.sqrt(MAX_PIXELS / (nh * nv))
        nh, nv = max(1, int(nh * k)), max(1, int(nv * k))
    h0, h1, v0, v1 = map(float, window)
    h = h0 + (np.arange(nh) + 0.5) * (h1 - h0) / nh
    v = v0 + (np.arange(nv) + 0.5) * (v1 - v0) / nv
    vv, hh = np.meshgrid(v, h, indexing="ij")
    pts = np.empty((nv, nh, 3))
    pts[..., ah], pts[..., av], pts[..., ac] = hh, vv, cut
    return _delta(scene, pts.reshape(-1, 3), quantity).reshape(nv, nh)


def volume(scene, lo, hi, shape=(96, 64, 64), quantity="n") -> np.ndarray:
    nz, ny, nx = shape
    z = np.linspace(lo[2], hi[2], nz)
    y = np.linspace(lo[1], hi[1], ny)
    x = np.linspace(lo[0], hi[0], nx)
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    pts = np.stack([xx, yy, zz], -1).reshape(-1, 3)
    return _delta(scene, pts, quantity).reshape(shape)


def decode(b: dict) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b["data"]), dtype="<f4").reshape(b["shape"])


def encode(a: np.ndarray) -> dict:
    a = np.ascontiguousarray(a, dtype="<f4")
    return {"shape": list(a.shape), "data": base64.b64encode(a.tobytes()).decode("ascii")}
