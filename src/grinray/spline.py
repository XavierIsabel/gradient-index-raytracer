"""Approximating uniform cubic B-spline on a regular 3D grid.

The grid samples are used directly as B-spline control points (one control
point per node, centred on it). The resulting function

    f(x) = sum_ijk c_ijk B((x - x_i)/dx) B((y - y_j)/dy) B((z - z_k)/dz)

is C2 (continuous value, gradient and Hessian). Because the cubic B-spline
weights are non-negative and sum to one, f is a local weighted average of
the samples and can never leave the range [min(c), max(c)]: no overshoot or
ringing near sharp features. The price is mild smoothing: at a node,
f = (c_{i-1} + 4 c_i + c_{i+1}) / 6 per axis, i.e. a bias of about
(dx^2 / 6) * f'' . Linear data is reproduced exactly.

Near the faces the control grid is padded by repeating the edge values, which
keeps the no-overshoot property. Only use the spline inside the grid box.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

_CHUNK = 32768  # points per evaluation batch; bounds the (M, 4, 4, 4) gather


def _basis(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cubic B-spline weights on a cell and their first/second t-derivatives.

    ``t`` in [0, 1] is the fractional position in the cell; the 4 columns
    belong to control points i-1, i, i+1, i+2. Shapes: (M, 4) each.
    """
    t2 = t * t
    t3 = t2 * t
    omt = 1.0 - t
    w = (
        np.stack(
            [omt**3, 3.0 * t3 - 6.0 * t2 + 4.0, -3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0, t3], axis=-1
        )
        / 6.0
    )
    dw = np.stack([-(omt**2), 3.0 * t2 - 4.0 * t, -3.0 * t2 + 2.0 * t + 1.0, t2], axis=-1) / 2.0
    d2w = np.stack([omt, 3.0 * t - 2.0, 1.0 - 3.0 * t, t], axis=-1)
    return w, dw, d2w


class CubicBSpline3D:
    """C2 approximating cubic B-spline with the grid samples as control points.

    Parameters
    ----------
    values:
        Control values, shape (Nx, Ny, Nz), each N >= 2. ``values[i, j, k]``
        sits at ``origin + (i, j, k) * spacing``.
    spacing:
        Grid spacing, scalar or per axis (m).
    origin:
        Position of node ``[0, 0, 0]`` (m).
    """

    def __init__(self, values: ArrayLike, spacing: ArrayLike, origin: ArrayLike = (0, 0, 0)):
        values = np.asarray(values, dtype=float)
        if values.ndim != 3:
            raise ValueError(f"values must be a 3D array, got shape {values.shape}")
        if min(values.shape) < 2:
            raise ValueError(f"need at least 2 samples per axis, got shape {values.shape}")
        if not np.all(np.isfinite(values)):
            raise ValueError("values contain NaN or inf")
        self.shape = values.shape
        self.spacing = np.broadcast_to(np.asarray(spacing, dtype=float), (3,)).copy()
        self.origin = np.broadcast_to(np.asarray(origin, dtype=float), (3,)).copy()
        if np.any(self.spacing <= 0):
            raise ValueError("spacing must be positive")
        self.value_range = (float(values.min()), float(values.max()))

        padded = np.pad(values, 1, mode="edge")
        self._coef = np.ascontiguousarray(padded).ravel()
        ps = padded.shape
        self._strides = np.array([ps[1] * ps[2], ps[2], 1])
        self._max_cell = np.array(self.shape) - 2

    def evaluate(
        self, points: ArrayLike, hessian: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Value, gradient and (optionally) Hessian at ``points`` (shape (..., 3)).

        Returns arrays of shape (...), (..., 3) and (..., 3, 3) (or None).
        """
        pts = np.asarray(points, dtype=float)
        if pts.shape[-1] != 3:
            raise ValueError(f"points must have shape (..., 3), got {pts.shape}")
        lead = pts.shape[:-1]
        flat = pts.reshape(-1, 3)
        m = len(flat)
        value = np.empty(m)
        grad = np.empty((m, 3))
        hess = np.empty((m, 3, 3)) if hessian else None
        for start in range(0, m, _CHUNK):
            sl = slice(start, start + _CHUNK)
            v, g, h = self._evaluate_chunk(flat[sl], hessian)
            value[sl], grad[sl] = v, g
            if hessian:
                hess[sl] = h
        return (
            value.reshape(lead),
            grad.reshape(lead + (3,)),
            hess.reshape(lead + (3, 3)) if hessian else None,
        )

    def _evaluate_chunk(self, pts: np.ndarray, hessian: bool):
        u = (pts - self.origin) / self.spacing
        cell = np.clip(np.floor(np.nan_to_num(u)).astype(np.intp), 0, self._max_cell)
        t = u - cell
        wx, dwx, d2wx = _basis(t[:, 0])
        wy, dwy, d2wy = _basis(t[:, 1])
        wz, dwz, d2wz = _basis(t[:, 2])

        offs = np.arange(4)
        ix = (cell[:, 0, None] + offs) * self._strides[0]
        iy = (cell[:, 1, None] + offs) * self._strides[1]
        iz = cell[:, 2, None] + offs
        c = self._coef[ix[:, :, None, None] + iy[:, None, :, None] + iz[:, None, None, :]]

        def dot_last(a, w):
            return np.einsum("m...c,mc->m...", a, w)

        # Contract z, then y, then x; each branch carries one derivative order.
        z0, z1 = dot_last(c, wz), dot_last(c, dwz)
        z0y0, z0y1, z1y0 = dot_last(z0, wy), dot_last(z0, dwy), dot_last(z1, wy)

        value = dot_last(z0y0, wx)
        grad = np.stack([dot_last(z0y0, dwx), dot_last(z0y1, wx), dot_last(z1y0, wx)], axis=-1)
        grad /= self.spacing
        if not hessian:
            return value, grad, None

        z2 = dot_last(c, d2wz)
        hxx = dot_last(z0y0, d2wx)
        hyy = dot_last(dot_last(z0, d2wy), wx)
        hzz = dot_last(dot_last(z2, wy), wx)
        hxy = dot_last(z0y1, dwx)
        hxz = dot_last(z1y0, dwx)
        hyz = dot_last(dot_last(z1, dwy), wx)
        hess = np.stack(
            [
                np.stack([hxx, hxy, hxz], axis=-1),
                np.stack([hxy, hyy, hyz], axis=-1),
                np.stack([hxz, hyz, hzz], axis=-1),
            ],
            axis=-2,
        )
        hess /= self.spacing[:, None] * self.spacing[None, :]
        return value, grad, hess
