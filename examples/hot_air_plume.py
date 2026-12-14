"""Hot-air plume in front of a dotted background, imaged by a GRIN rod lens.

Layout along z (optical axis):

    background plane (z = -0.30 m)  ->  plume, 10 cm cube centred at z = 0
    ->  GRIN lens, entry face at z = +0.25 m  ->  sensor

The rod has no mount: light passing beside it reaches the sensor unfocused.

The scene is traced twice: once with the sensor focused on the background
plane (the plume shows up as a distortion of the dot pattern: this is how
background-oriented schlieren works), and once focused on the plume centre
plane (almost no contrast: a transparent object in focus is nearly
invisible, see the README).

Outputs go to examples/output/: two PNG images, the raw hits (.npz) and
validity_summary.txt.

Run with:  uv run python examples/hot_air_plume.py
"""

from __future__ import annotations

import time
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
    Scene,
    TraceOptions,
    ValidityWarning,
    background_plane,
    grid_coordinates,
    ideal_gas_density,
    index_from_density,
    random_dot_pattern,
    trace,
)
from grinray.expr import compile_state
from grinray.materials import CATALOGUE

OUT = Path(__file__).parent / "output"

# --- physical parameters -------------------------------------------------------
WAVELENGTH = 550e-9
P_ATM = 101325.0  # Pa
M_AIR = CATALOGUE["air"].molar_mass  # kg/mol (Ciddor 1996, 450 ppm CO2)
T_AMBIENT = 300.0  # K
T_PEAK = 600.0  # K
SIGMA_HOT = 0.015  # m
# K of air at this wavelength from the catalogue (Ciddor 1996; independent of T here)
K_AIR = float(compile_state(CATALOGUE["air"].k_formula(), WAVELENGTH).evaluate(
    np.zeros((1, 3)), np.array([T_AMBIENT]), np.array([P_ATM]))[0][0])  # fmt: skip
N_AMBIENT = float(index_from_density(ideal_gas_density(P_ATM, T_AMBIENT, M_AIR), K_AIR))

# --- geometry --------------------------------------------------------------------
CUBE = 0.10  # m, plume grid edge
DX = 1e-3  # m
Z_BACKGROUND = -0.30
Z_LENS = 0.25
BACKGROUND_WIDTH = 0.12
N_DOTS = 64  # background points per side
N_CONE = 5  # angular grid per background point

# Resolution of the run. Rays per pixel sets the noise level (check [d]).
SENSOR_PIXELS = 48


def build_scene() -> tuple[Scene, GrinRodLens]:
    shape = (round(CUBE / DX) + 1,) * 3
    origin = np.full(3, -CUBE / 2)
    x = grid_coordinates(shape, DX, origin)
    temperature = T_AMBIENT + (T_PEAK - T_AMBIENT) * np.exp(
        -(x**2).sum(axis=-1) / (2 * SIGMA_HOT**2)
    )
    rho = ideal_gas_density(P_ATM, temperature, M_AIR)
    plume = Component.from_grid(rho, DX, origin, N_AMBIENT, k=K_AIR, name="hot plume")

    lens = GrinRodLens.from_focal_length(
        focal_length=0.100, n0=1.5, radius=12.5e-3, length=0.020,
        z_entry=Z_LENS, ramp=50e-6, n_ambient=N_AMBIENT,
    )  # fmt: skip
    scene = Scene(N_AMBIENT)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ValidityWarning)
        scene.add(plume)
        scene.add(lens.component())
    for w in caught:
        print(f"  warning: {w.message}")
    return scene, lens


def build_background(lens: GrinRodLens, n_dots: int = N_DOTS, n_cone: int = N_CONE):
    pattern = random_dot_pattern(n_dots, n_dots, dot_fraction=0.3, seed=1)
    distance = lens.z_entry - Z_BACKGROUND
    cone = np.arctan(lens.radius / distance)
    rays = background_plane(
        center=(0, 0, Z_BACKGROUND), normal=(0, 0, 1),
        width=BACKGROUND_WIDTH, height=BACKGROUND_WIDTH, pattern=pattern,
        cone_half_angle=cone, n_cone=n_cone, aim_point=(0, 0, lens.z_entry),
        up=(1, 0, 0),
    )  # fmt: skip
    return rays, pattern


def sensor_for(
    lens: GrinRodLens, z_object: float, object_width: float, pixels: int = SENSOR_PIXELS
) -> Detector:
    """Sensor at the paraxial image of z_object, sized to cover object_width."""
    size = abs(lens.magnification(z_object)) * object_width
    return Detector.at_image_of(lens, z_object, size, size, (pixels, pixels), u_axis=(1, 0, 0))


def run(name, scene, lens, rays, z_object, object_width, checkpoints):
    detector = sensor_for(lens, z_object, object_width)
    print(f"\n=== {name}: sensor at z = {detector.center[2]:.5f} m "
          f"(images z = {z_object} m, magnification {lens.magnification(z_object):.4f})")  # fmt: skip
    t0 = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ValidityWarning)
        result = trace(scene, rays, detector, TraceOptions(wavelength=WAVELENGTH), checkpoints)
    print(f"  traced {len(rays)} rays in {time.time() - t0:.1f} s")
    for w in caught:
        print(f"  warning: {w.message}")
    print("  " + str(result.report).replace("\n", "\n  "))

    hits = result.hits
    image = detector.image(hits)
    np.savez_compressed(
        OUT / f"{name}_hits.npz",
        positions=hits.positions, directions=hits.directions, opl=hits.opl,
        weights=hits.weights, uv=hits.uv, ray_index=hits.ray_index, flags=hits.flags,
        image=image,
    )  # fmt: skip
    return detector, image, result


def reference_image(lens, rays, detector):
    """Same rays and sensor without the plume (cheap: nothing but the lens)."""
    empty = Scene(N_AMBIENT)
    empty.add(lens.component())
    ref = trace(empty, rays, detector, TraceOptions(wavelength=WAVELENGTH), warn=False)
    return detector.image(ref.hits)


def plume_signal(image, reference):
    """RMS of (with plume - without plume) relative to the mean lit reference pixel."""
    lit = reference > 0
    return float(np.sqrt(np.mean((image - reference)[lit] ** 2)) / reference[lit].mean())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"K_air = {K_AIR:.6e} m^3/kg, n_ambient (300 K, 1 atm) = {N_AMBIENT:.8f}")
    scene, lens = build_scene()
    print(f"lens: g = {lens.g:.4f} 1/m, f = {lens.focal_length * 1e3:.3f} mm, "
          f"BFD = {lens.back_focal_distance * 1e3:.3f} mm")  # fmt: skip
    rays, _ = build_background(lens)
    # Checkpoints between plume and lens: do rays cross because of the plume?
    # (Behind the lens every family of parallel rays focuses by design.)
    checkpoints = [0.06, 0.12, 0.18, 0.24]

    runs = [
        ("focus_background", Z_BACKGROUND, BACKGROUND_WIDTH),
        ("focus_plume", 0.0, CUBE),
    ]
    results = []
    for name, z_obj, width in runs:
        det, img, res = run(name, scene, lens, rays, z_obj, width, checkpoints)
        ref = reference_image(lens, rays, det)
        results.append((name, det, img, ref, res))
        print(f"  plume signal |with - without plume| / mean = {plume_signal(img, ref):.4f}")

    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    titles = {"focus_background": "Focused on background", "focus_plume": "Focused on plume centre"}
    for row, (name, det, img, ref, _) in zip(axes, results):
        ext = np.array(det.extent) * 1e3
        im = row[0].imshow(img, origin="lower", extent=ext, cmap="gray")
        row[0].set_title(f"{titles[name]}: image")
        fig.colorbar(im, ax=row[0], label="power per pixel (W)")
        diff = img - ref
        vmax = np.abs(diff).max() or 1.0
        im = row[1].imshow(diff, origin="lower", extent=ext, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        row[1].set_title(f"{titles[name]}: with minus without plume\n"
                         f"RMS / mean = {plume_signal(img, ref):.3f}")  # fmt: skip
        fig.colorbar(im, ax=row[1], label="power per pixel (W)")
        for ax in row:
            ax.set_xlabel("u (mm)")
            ax.set_ylabel("v (mm)")
    fig.tight_layout()
    fig.savefig(OUT / "plume_images.png", dpi=120)

    with open(OUT / "validity_summary.txt", "w") as fh:
        fh.write(f"n_ambient = {N_AMBIENT:.8f}; K_air = {K_AIR:.6e} m^3/kg\n")
        fh.write(f"lens g = {lens.g:.6f} 1/m, f = {lens.focal_length:.6f} m\n")
        for name, det, img, ref, res in results:
            fh.write(f"\n=== {name} (sensor z = {det.center[2]:.6f} m) ===\n{res.report}\n")
            fh.write(f"plume signal (RMS of with - without plume, / mean): "
                     f"{plume_signal(img, ref):.4f}\n")  # fmt: skip
    print(f"\nSaved {OUT / 'plume_images.png'} and {OUT / 'validity_summary.txt'}")


if __name__ == "__main__":
    main()
