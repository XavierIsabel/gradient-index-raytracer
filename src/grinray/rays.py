"""Ray bundles: the launch state shared by all sources."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from grinray.workflow import Stage

PARALLEL_TOL = 1e-12  # |up − (up·w) w| below this: 'up' is parallel to the axis


@dataclass
class RayBundle:
    """A set of rays to launch.

    Attributes
    ----------
    origins:
        Start positions, shape (M, 3), in metres.
    directions:
        Propagation directions, shape (M, 3) or (3,) for all rays; normalised.
    weights:
        Power carried by each ray, shape (M,) or scalar, in watts.
    grid_index:
        Optional (M, k) integer position of each ray in a structured launch
        grid (k >= 2). Neighbouring rays along ``quad_axes`` form the quads
        used by the ray-crossing / caustic check; the remaining axes label
        independent families (e.g. one family per emission angle).
    quad_axes:
        The two grid axes that span the quads.
    """

    origins: np.ndarray
    directions: np.ndarray
    weights: np.ndarray
    grid_index: np.ndarray | None = None
    quad_axes: tuple[int, int] = (0, 1)
    description: Stage | None = None  # set by the source functions

    def __post_init__(self) -> None:
        self.origins = np.atleast_2d(np.asarray(self.origins, dtype=float))
        if self.origins.ndim != 2 or self.origins.shape[-1] != 3:
            raise ValueError(f"origins must have shape (M, 3), got {self.origins.shape}")
        d = np.broadcast_to(np.asarray(self.directions, dtype=float), self.origins.shape)
        norm = np.linalg.norm(d, axis=-1, keepdims=True)
        if np.any(norm == 0):
            raise ValueError("ray directions must be non-zero")
        self.directions = d / norm
        self.weights = np.broadcast_to(
            np.asarray(self.weights, dtype=float), (len(self.origins),)
        ).copy()
        if self.grid_index is not None:
            self.grid_index = np.asarray(self.grid_index, dtype=np.intp)
            if self.grid_index.shape[0] != len(self.origins) or self.grid_index.ndim != 2:
                raise ValueError("grid_index must have shape (M, k)")

    def __len__(self) -> int:
        return len(self.origins)

    @property
    def grid_shape(self) -> tuple[int, ...] | None:
        if self.grid_index is None:
            return None
        return tuple(int(v) + 1 for v in self.grid_index.max(axis=0))


def orthonormal_frame(axis: np.ndarray, up: np.ndarray | None = None) -> tuple[np.ndarray, ...]:
    """Return unit vectors ``(u, v, w)`` with ``w`` along ``axis``, right-handed.

    ``u`` is taken from ``up`` projected perpendicular to ``axis`` when given,
    otherwise from whichever coordinate axis is least parallel to ``axis``.
    """
    w = np.asarray(axis, dtype=float)
    w = w / np.linalg.norm(w)
    if up is None:
        up = np.eye(3)[np.argmin(np.abs(w))]
    u = np.asarray(up, dtype=float) - np.dot(up, w) * w
    nu = np.linalg.norm(u)
    if nu < PARALLEL_TOL:
        raise ValueError("'up' vector is parallel to the axis")
    u = u / nu
    v = np.cross(w, u)
    return u, v, w


def orthonormal_frames(axes: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, ...]:
    """Vectorised ``orthonormal_frame`` for axes of shape (M, 3) and one ``up``."""
    w = axes / np.linalg.norm(axes, axis=-1, keepdims=True)
    u = up - (w @ up)[:, None] * w
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    return u, np.cross(w, u), w
