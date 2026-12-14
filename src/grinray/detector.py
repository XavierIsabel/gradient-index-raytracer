"""Planar pixel detector (sensor)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from grinray.rays import orthonormal_frame
from grinray.workflow import Stage, fmt


@dataclass
class DetectorHits:
    """Raw per-ray record of every ray that reached the detector plane.

    Kept un-binned so later modules can build phase / interference images
    from the optical path lengths.

    Attributes
    ----------
    positions:      (K, 3) hit points (m).
    directions:     (K, 3) unit propagation directions at the hit.
    opl:            (K,) optical path length from launch to hit (m).
    weights:        (K,) ray power (W).
    uv:             (K, 2) in-plane coordinates relative to the detector centre (m).
    ray_index:      (K,) index of the ray in the launched bundle.
    on_sensor:      (K,) hit lies inside the pixel area.
    flags:          (K,) ``ValidityFlag`` bits of the ray.
    max_eta:        (K,) largest slow-variation parameter along the ray.
    fresnel_ratio:  (K,) distance after the critical feature / its w^2/lambda0.
    """

    positions: np.ndarray
    directions: np.ndarray
    opl: np.ndarray
    weights: np.ndarray
    uv: np.ndarray
    ray_index: np.ndarray
    on_sensor: np.ndarray
    flags: np.ndarray
    max_eta: np.ndarray
    fresnel_ratio: np.ndarray

    def __len__(self) -> int:
        return len(self.opl)


@dataclass
class PixelStatistics:
    """Ray-count noise of a detector image (validity check d)."""

    counts: np.ndarray  # rays per pixel, shape (n_v, n_u)
    lit_pixels: int
    mean_rays_per_lit_pixel: float
    min_rays_per_lit_pixel: int
    median_relative_noise: float  # 1 / sqrt(count), over lit pixels
    max_relative_noise: float

    def __str__(self) -> str:
        return (
            f"{self.lit_pixels} lit pixels, {self.mean_rays_per_lit_pixel:.1f} rays/pixel "
            f"on average (min {self.min_rays_per_lit_pixel}); relative noise 1/sqrt(N): "
            f"median {self.median_relative_noise:.3f}, worst {self.max_relative_noise:.3f}"
        )


@dataclass
class Detector:
    """A plane with a rectangular pixel grid.

    The plane passes through ``center`` with unit ``normal``. Rays stop when
    they cross the plane from either side anywhere on the (infinite) plane;
    only hits inside the ``width`` x ``height`` rectangle are binned. ``u_axis``
    fixes the in-plane orientation; ``v = normal x u``.

    Images are indexed ``image[iv, iu]`` (row = v, column = u), increasing
    along +v and +u; display with ``imshow(img, origin="lower", extent=...)``.
    """

    center: ArrayLike
    normal: ArrayLike
    width: float
    height: float
    pixels: tuple[int, int]  # (n_u, n_v)
    u_axis: ArrayLike | None = None
    placement: str = "placed by the user"
    u: np.ndarray = field(init=False)
    v: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.center = np.asarray(self.center, dtype=float)
        self.u, self.v, self.normal = orthonormal_frame(np.asarray(self.normal, float), self.u_axis)

    @classmethod
    def at_image_of(cls, lens, z_object: float, width: float, height: float, pixels, **kw):
        """Sensor at the paraxial image of the plane ``z_object`` formed by ``lens``."""
        z = lens.image_plane_z(z_object)
        mag = lens.magnification(z_object)
        note = (
            f"paraxial image of the plane z = {fmt(z_object)} m through the lens "
            f"(2×2 ray-transfer matrices, ramps as sharp faces); magnification {fmt(mag)}"
        )
        return cls((0.0, 0.0, z), (0, 0, 1), width, height, pixels, placement=note, **kw)

    def describe(self) -> Stage:
        du, dv = self.pixel_size
        return Stage(
            key="sensor",
            title="Sensor plane",
            model="plane with pixels; stops rays",
            what="Rays stop where they cross this plane. For each one the position, "
            "direction, optical path length, power and validity flags are stored raw.",
            params={
                "centre": "(" + ", ".join(fmt(float(v)) for v in self.center) + ") m",
                "size": f"{fmt(self.width)} × {fmt(self.height)} m",
                "pixels": f"{self.pixels[0]} × {self.pixels[1]} ({fmt(du)} × {fmt(dv)} m each)",
                "placement": self.placement,
            },
            assumptions=["the plane is infinite for stopping; only the pixel area is imaged"],
            code="grinray.detector.Detector",
            kind="output",
        )

    @property
    def pixel_size(self) -> tuple[float, float]:
        return self.width / self.pixels[0], self.height / self.pixels[1]

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """(u_min, u_max, v_min, v_max) for ``imshow(..., origin="lower")``."""
        return (-self.width / 2, self.width / 2, -self.height / 2, self.height / 2)

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        """Distance of points from the plane along its normal."""
        return (points - self.center) @ self.normal

    def to_local(self, points: np.ndarray) -> np.ndarray:
        """In-plane (u, v) of points relative to the centre."""
        rel = points - self.center
        return np.stack([rel @ self.u, rel @ self.v], axis=-1)

    def make_hits(self, positions, directions, opl, weights, ray_index, flags, max_eta, fresnel):
        """The raw record of rays that reached the plane."""
        uv = self.to_local(positions)
        on = (np.abs(uv[:, 0]) <= self.width / 2) & (np.abs(uv[:, 1]) <= self.height / 2)
        return DetectorHits(
            positions, directions, opl, weights, uv, ray_index, on, flags, max_eta, fresnel
        )

    def _histogram(self, hits: DetectorHits, weights) -> np.ndarray:
        """Sum of ``weights`` per pixel, shape (n_v, n_u)."""
        n_u, n_v = self.pixels
        img, _, _ = np.histogram2d(
            hits.uv[:, 1],
            hits.uv[:, 0],
            bins=(n_v, n_u),
            range=[[-self.height / 2, self.height / 2], [-self.width / 2, self.width / 2]],
            weights=weights,
        )
        return img

    def image(self, hits: DetectorHits, weights: np.ndarray | None = None) -> np.ndarray:
        """Intensity image: summed ray weight (W) per pixel, shape (n_v, n_u).

        ``weights`` replaces the hits' own power (e.g. after stops)."""
        return self._histogram(hits, hits.weights if weights is None else weights)

    def pixel_statistics(self, hits: DetectorHits) -> PixelStatistics:
        """Rays per pixel and the relative shot-like noise 1/sqrt(count).

        Only rays with non-zero weight count: they are the ones that carry
        the image.
        """
        counts = self._histogram(hits, (hits.weights > 0).astype(float)).astype(int)
        lit = counts[counts > 0]
        if lit.size == 0:
            return PixelStatistics(counts, 0, 0.0, 0, np.inf, np.inf)
        noise = 1.0 / np.sqrt(lit)
        return PixelStatistics(
            counts, int(lit.size), float(lit.mean()), int(lit.min()),
            float(np.median(noise)), float(noise.max()),
        )  # fmt: skip
