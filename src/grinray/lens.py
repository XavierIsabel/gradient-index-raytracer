"""Gradient-index (GRIN) rod: paraxial helper and component builder.

Rod along z, axis at (x0, y0), radius a, length L between the face centres
z_entry and z_exit = z_entry + L. Radial profile

    n_rod(rho) = n0 * (1 - g^2 rho^2 / 2).

In the scene the rod is an ordinary ``Component`` (``component()``): a box of
2a x 2a x (L + l_r) whose direct index is n_rod, blended to the ambient index
over the ramp length l_r at all six faces (so the entry and exit faces are
ramps centred on z_entry and z_exit). There is no aperture stop: light that
passes beside the rod is not blocked.

This class keeps the paraxial optics of the ideal rod (sharp faces): g from a
focal length, back focal distance, image plane, magnification, NA.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from grinray import paraxial
from grinray.component import Component, ExpressionScalar

# Largest g*L on the first increasing branch of g*sin(g*L): tan(x) = -x.
_GL_MAX = 2.028757838110434
_G_BRACKET_MIN = 1e-12  # × 1/L: lower end of the search for g (g = 0 is a trivial root)
_G_TOL = 1e-15  # absolute and relative tolerance of the root g


@dataclass
class GrinRodLens:
    """A GRIN rod with n(ρ) = n0 (1 − g²ρ²/2): paraxial optics and its scene component."""

    n0: float
    g: float
    radius: float
    length: float
    z_entry: float
    ramp: float
    n_ambient: float
    axis_xy: tuple[float, float] = (0.0, 0.0)
    target_focal_length: float | None = None  # set by from_focal_length

    def __post_init__(self) -> None:
        if self.ramp <= 0 or self.ramp >= self.length:
            raise ValueError("ramp length must satisfy 0 < l_r < L")
        if self.g <= 0 or self.radius <= 0:
            raise ValueError("g and radius must be positive")
        if self.n_rod(self.radius) <= 0:
            raise ValueError("n_rod(a) <= 0: g * a too large")
        self.axis_xy = np.asarray(self.axis_xy, dtype=float)

    @classmethod
    def from_focal_length(
        cls,
        focal_length: float,
        n0: float,
        radius: float,
        length: float,
        z_entry: float,
        ramp: float,
        n_ambient: float = 1.0,
        axis_xy: tuple[float, float] = (0.0, 0.0),
    ) -> GrinRodLens:
        """Solve n_amb / f = n0 g sin(g L) for g (smallest root).

        With n_amb = 1 this is the textbook f = 1 / (n0 g sin(g L)).
        """
        target = n_ambient / focal_length

        def power(g):
            return n0 * g * np.sin(g * length) - target

        g_hi = _GL_MAX / length
        if power(g_hi) < 0:
            raise ValueError(
                f"focal length {focal_length} m is shorter than any rod of length {length} m "
                f"and n0={n0} can reach"
            )
        g = brentq(power, _G_BRACKET_MIN / length, g_hi, xtol=_G_TOL, rtol=_G_TOL)
        return cls(n0, g, radius, length, z_entry, ramp, n_ambient, axis_xy, focal_length)

    # --- geometry -----------------------------------------------------------
    @property
    def z_exit(self) -> float:
        return self.z_entry + self.length

    @property
    def z_start(self) -> float:
        return self.z_entry - 0.5 * self.ramp

    @property
    def z_end(self) -> float:
        return self.z_exit + 0.5 * self.ramp

    # --- index ---------------------------------------------------------------
    def n_rod(self, rho: np.ndarray | float) -> np.ndarray | float:
        return self.n0 * (1.0 - 0.5 * self.g**2 * np.asarray(rho) ** 2)

    def index_expression(self) -> str:
        """n(x, y, z) in the rod's local coordinates (x, y from its axis)."""
        return f"{self.n0!r}*(1 - {self.g!r}**2*(x**2 + y**2)/2)"

    def box(self) -> tuple[np.ndarray, np.ndarray]:
        """Centre and size of the component box (faces at z_start and z_end)."""
        center = np.array([*self.axis_xy, self.z_entry + 0.5 * self.length])
        size = np.array([2 * self.radius, 2 * self.radius, self.length + self.ramp])
        return center, size

    def component(self, name: str = "GRIN rod") -> Component:
        """The rod as a scene component (direct index, faces ramped over l_r)."""
        center, size = self.box()
        return Component(
            center, size, self.ramp, self.n_ambient,
            index=ExpressionScalar(self.index_expression()), name=name,
        )  # fmt: skip

    # --- paraxial optics -----------------------------------------------------
    def matrix(self) -> np.ndarray:
        """Entry-face to exit-face ray-transfer matrix (ramps -> sharp faces)."""
        return paraxial.grin_rod(self.n0, self.g, self.length)

    @property
    def focal_length(self) -> float:
        """Effective focal length n_amb / (n0 g sin gL) (paraxial)."""
        return self.n_ambient / (self.n0 * self.g * np.sin(self.g * self.length))

    @property
    def back_focal_distance(self) -> float:
        """Exit face to paraxial focus: n_amb / (n0 g tan gL)."""
        return self.n_ambient / (self.n0 * self.g * np.tan(self.g * self.length))

    @property
    def numerical_aperture(self) -> float:
        """Image-side NA for a collimated beam filling the aperture."""
        v = self.n0 * self.g * self.radius * np.sin(self.g * self.length)  # reduced angle
        return self.n_ambient * np.sin(np.arctan(v / self.n_ambient))

    def diffraction_spot(self, wavelength: float) -> float:
        """Diffraction-limited spot size lambda0 / (2 NA) at the focus."""
        return wavelength / (2.0 * self.numerical_aperture)

    def image_plane_z(self, z_object: float) -> float:
        """z of the paraxial image of the plane z_object (object before the lens).

        Uses ambient free space up to the entry face, the rod matrix (ramps
        approximated as sharp faces at z_entry and z_exit), then free space.
        """
        d1 = self.z_entry - z_object
        if d1 <= 0:
            raise ValueError("object plane must lie before the lens entry face")
        system = self.matrix() @ paraxial.free_space(d1, self.n_ambient)
        return self.z_exit + paraxial.image_distance(system, self.n_ambient)

    def magnification(self, z_object: float) -> float:
        """Paraxial lateral magnification between z_object and its image."""
        d1 = self.z_entry - z_object
        system = self.matrix() @ paraxial.free_space(d1, self.n_ambient)
        d2 = paraxial.image_distance(system, self.n_ambient)
        return float((paraxial.free_space(d2, self.n_ambient) @ system)[0, 0])
