"""Paraxial 2x2 ray-transfer matrices in reduced coordinates.

Ray vector (y, V) with y the height and V = n * dy/dz the reduced angle.
With these variables a flat interface between indices n1 and n2 is the
identity (paraxial Snell: n1 u1 = n2 u2), and every matrix has det = 1.
"""

from __future__ import annotations

import numpy as np


def free_space(distance: float, n: float) -> np.ndarray:
    """Propagation over ``distance`` in a homogeneous medium of index ``n``."""
    return np.array([[1.0, distance / n], [0.0, 1.0]])


def grin_rod(n0: float, g: float, length: float) -> np.ndarray:
    """Rod with n(rho) = n0 (1 - g^2 rho^2 / 2), from entry face to exit face.

    Faces are sharp and flat (identity in reduced coordinates).
    """
    c, s = np.cos(g * length), np.sin(g * length)
    return np.array([[c, s / (n0 * g)], [-n0 * g * s, c]])


def image_distance(system: np.ndarray, n_image: float) -> float:
    """Distance after ``system`` at which the object plane is imaged (B = 0)."""
    b, d = system[0, 1], system[1, 1]
    return -n_image * b / d
