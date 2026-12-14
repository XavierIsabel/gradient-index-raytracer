"""Make the README figures (about a minute).

Run with:  uv run python docs/figures/make_figures.py
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from grinray import (
    Component,
    Detector,
    GrinRodLens,
    RayBundle,
    Scene,
    TraceOptions,
    ValidityFlag,
    ValidityWarning,
    collimated_beam,
    grid_coordinates,
    trace,
)

OUT = Path(__file__).parent
LAM = 550e-9
INK = "#1f2328"
FLAG = "#d1495b"
OK = "#2b6cb0"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#888", "axes.labelcolor": INK,
                     "xtick.color": "#555", "ytick.color": "#555"})  # fmt: skip


def quiet_trace(scene, rays, det, cps, **opts):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ValidityWarning)
        return trace(scene, rays, det, TraceOptions(wavelength=LAM, **opts), checkpoints=cps)


def shade(ax, scene, z0, z1, x0, x1, cmap, nz=900, nx=300):
    z = np.linspace(z0, z1, nz)
    x = np.linspace(x0, x1, nx)
    pts = np.stack(np.meshgrid(x, 0 * x[:1], z, indexing="ij"), -1).reshape(-1, 3)
    n = scene.evaluate(pts)[0].reshape(nx, nz) - scene.n_ambient
    lim = np.abs(n).max()
    ax.imshow(n, extent=(z0 * 1e3, z1 * 1e3, x0 * 1e3, x1 * 1e3), origin="lower", cmap=cmap,
              vmin=-lim, vmax=lim, aspect="auto", interpolation="bilinear")  # fmt: skip
    return lim


def paths(result, rays):
    p = result.checkpoint_positions  # (C, M, 3)
    return np.concatenate([rays.origins[None], p], axis=0)


def grin_lens():
    """Hero figure: parallel rays focused by a gradient-index rod."""
    lens = GrinRodLens.from_focal_length(0.03, n0=1.5, radius=4e-3, length=0.02, z_entry=0.0,
                                         ramp=25e-6, n_ambient=1.0)  # fmt: skip
    scene = Scene(1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ValidityWarning)
        scene.add(lens.component())
    h = np.linspace(-0.9, 0.9, 25) * lens.radius
    rays = RayBundle(np.column_stack([h, 0 * h, np.full(h.size, -6e-3)]), [0, 0, 1], 1 / h.size)
    z_end = lens.z_exit + 1.8 * lens.back_focal_distance
    det = Detector((0, 0, z_end), (0, 0, 1), 0.03, 0.03, (16, 16))
    cps = np.linspace(-5.9e-3, z_end - 1e-5, 400)
    r = quiet_trace(scene, rays, det, cps)
    xyz = paths(r, rays)
    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=150)
    zz = np.linspace(-6e-3, z_end, 900)
    xx = np.linspace(-6e-3, 6e-3, 400)
    pts = np.stack(np.meshgrid(xx, [0.0], zz, indexing="ij"), -1).reshape(-1, 3)
    n = scene.evaluate(pts)[0].reshape(xx.size, zz.size)
    n_rim = 1.5 * (1 - (lens.g * lens.radius) ** 2 / 2)
    ax.imshow(np.where(n > 1.2, n, np.nan), extent=(-6, z_end * 1e3, -6, 6), origin="lower",
              cmap="Blues", vmin=n_rim - 0.6 * (1.5 - n_rim), vmax=1.5, aspect="auto",
              interpolation="bilinear")  # fmt: skip
    for i in range(h.size):
        ax.plot(xyz[:, i, 2] * 1e3, xyz[:, i, 0] * 1e3, color="#c05621", lw=0.8)
    ax.set_xlim(-6, z_end * 1e3)
    ax.set_ylim(-6, 6)
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("x (mm)")
    ax.set_title("A gradient-index rod: n falls from 1.5 on the axis toward the rim, so rays curve"
                 " inward and focus", fontsize=9.5, color=INK, loc="left")  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "grin_lens.png")
    plt.close(fig)


def flagged_bumps():
    """Validity figure: a wide and a narrow index bump, rays coloured by the diffraction check."""
    s_wide, s_narrow, dn = 1.5e-3, 0.12e-3, 1e-2
    dx = s_narrow / 4
    lo = np.array([-9e-3, -1.5e-3, -1.5e-3])
    shape = tuple(round(float(v)) + 1 for v in -2 * lo / dx)
    x = grid_coordinates(shape, dx, lo)
    yz2 = x[..., 1] ** 2 + x[..., 2] ** 2
    n = (1.0 + dn * np.exp(-((x[..., 0] - 4.5e-3) ** 2 + yz2) / (2 * s_wide**2))
         + dn * np.exp(-((x[..., 0] + 4.5e-3) ** 2 + yz2) / (2 * s_narrow**2)))  # fmt: skip
    scene = Scene(1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ValidityWarning)
        scene.add(Component.from_grid(n, dx, lo, 1.0, name="two bumps"))
    h = np.linspace(-8e-3, 8e-3, 81)
    rays = RayBundle(np.column_stack([h, 0 * h, np.full(h.size, -3e-3)]), [0, 0, 1], 1 / h.size)
    z_end = 0.06
    det = Detector((0, 0, z_end), (0, 0, 1), 0.05, 0.05, (8, 8))
    cps = np.linspace(-3e-3 + 1e-6, z_end - 1e-6, 400)
    r = quiet_trace(scene, rays, det, cps, noise_max=1.0)
    xyz = paths(r, rays)
    bad = (r.flags & ValidityFlag.DIFFRACTION) != 0
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
    zz = np.linspace(-3e-3, z_end, 900)
    xx = np.linspace(-9e-3, 9e-3, 600)
    pts = np.stack(np.meshgrid(xx, [0.0], zz, indexing="ij"), -1).reshape(-1, 3)
    dn_map = scene.evaluate(pts)[0].reshape(xx.size, zz.size) - 1.0
    ax.imshow(dn_map, extent=(-3, z_end * 1e3, -9, 9), origin="lower", cmap="Greys", vmin=0,
              vmax=dn * 1.3, aspect="auto", interpolation="bilinear")  # fmt: skip
    for i in np.argsort(bad):
        ax.plot(xyz[:, i, 2] * 1e3, xyz[:, i, 0] * 1e3, color=FLAG if bad[i] else OK,
                lw=1.2 if bad[i] else 0.6)  # fmt: skip
    ax.plot([], [], color=OK, label="ray optics holds")
    ax.plot([], [], color=FLAG, label="flagged: diffraction would matter here")
    ax.legend(loc="center right", frameon=True, fontsize=8.5, facecolor="white", edgecolor="none")
    ax.annotate("wide bump, σ = 1.5 mm", (0, 4.5), (6, 7.2), fontsize=8.5, color=INK,
                arrowprops={"arrowstyle": "-", "color": "#666", "lw": 0.6})  # fmt: skip
    ax.annotate("narrow bump, σ = 0.12 mm", (0, -4.5), (6, -7.6), fontsize=8.5, color=INK,
                arrowprops={"arrowstyle": "-", "color": "#666", "lw": 0.6})  # fmt: skip
    ax.set_xlim(-3, z_end * 1e3)
    ax.set_ylim(-9, 9)
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("x (mm)")
    narrow, wide = int((bad & (h < 0)).sum()), int((bad & (h > 0)).sum())
    ax.set_title(f"Same peak index, two widths. Flagged rays: {narrow} through the narrow bump,"
                 f" {wide} near the wide bump's axis", fontsize=9.5, color=INK, loc="left")  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "validity_flags.png")
    plt.close(fig)
    return h[bad]


def plume_deflection():
    """Plume figure: how a 600 K hot-air plume shifts a grid of parallel rays 30 cm downstream."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
    import hot_air_plume as ex

    shape = (round(ex.CUBE / ex.DX) + 1,) * 3
    origin = np.full(3, -ex.CUBE / 2)
    x = grid_coordinates(shape, ex.DX, origin)
    temp = ex.T_AMBIENT + (ex.T_PEAK - ex.T_AMBIENT) * np.exp(
        -(x**2).sum(-1) / (2 * ex.SIGMA_HOT**2)
    )
    rho = ex.ideal_gas_density(ex.P_ATM, temp, ex.M_AIR)
    scene = Scene(ex.N_AMBIENT)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ValidityWarning)
        scene.add(Component.from_grid(rho, ex.DX, origin, ex.N_AMBIENT, k=ex.K_AIR, name="plume"))
    beam = collimated_beam((0, 0, -0.06), (0, 0, 1), width=0.09, n_u=19)
    z_det = 0.30
    det = Detector((0, 0, z_det), (0, 0, 1), 0.2, 0.2, (8, 8), u_axis=(1, 0, 0))
    r = quiet_trace(scene, beam, det, None, noise_max=1.0)
    end = r.positions
    straight = beam.origins + beam.directions * (z_det - beam.origins[:, 2:3])
    d = (end - straight)[:, :2]
    s = 1e6 * np.hypot(d[:, 0], d[:, 1])
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=150)
    g = np.linspace(-0.05, 0.05, 300)
    tz = ex.T_AMBIENT + (ex.T_PEAK - ex.T_AMBIENT) * np.exp(
        -(g[None, :] ** 2 + g[:, None] ** 2) / (2 * ex.SIGMA_HOT**2))  # fmt: skip
    im = ax.imshow(tz, extent=(-50, 50, -50, 50), origin="lower", cmap="Oranges", vmin=280,
                   vmax=620)  # fmt: skip
    fig.colorbar(im, ax=ax, label="plume temperature at its centre plane (K)", shrink=0.85)
    scale = 100.0
    ax.quiver(straight[:, 0] * 1e3, straight[:, 1] * 1e3, d[:, 0] * 1e3 * scale,
              d[:, 1] * 1e3 * scale, angles="xy", scale_units="xy", scale=1, color=INK,
              width=0.004)  # fmt: skip
    ax.set_xlim(-50, 50)
    ax.set_ylim(-50, 50)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(f"Hot air bends light outward. Ray shifts 30 cm downstream, drawn {scale:.0f}×"
                 f"\n(largest {s.max():.0f} µm)", fontsize=9.5, color=INK, loc="left")  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "plume_deflection.png")
    plt.close(fig)
    return s.max()


if __name__ == "__main__":
    grin_lens()
    print("largest plume shift (µm):", plume_deflection())
    print("flagged ray heights (m):", flagged_bumps())
