# Using the simulator

The scene editor, the file formats, the command line and the Python API in detail.

## The low-level API

Scenes can be built in Python from components, sources and detectors.

```python
from grinray import (
    Component,
    Detector,
    ExpressionScalar,
    GrinRodLens,
    Scene,
    Species,
    TraceOptions,
    collimated_beam,
    trace,
)
from grinray.expr import compile_state
from grinray.materials import CATALOGUE
from grinray.state import ConstantScalar, StateScalar

lam = 550e-9  # vacuum wavelength, m
T, p = ConstantScalar(300.0), ConstantScalar(101325.0)  # K, Pa
k_air = StateScalar(compile_state(CATALOGUE["air"].k_formula(), lam), T, p)  # Ciddor 1996
scene = Scene(n_ambient=1.000267)
rho = "1.1786*(1 - 0.3*exp(-(x**2 + y**2 + z**2)/(2*0.015**2)))"  # kg/m³, x y z in m
scene.add(
    Component(
        (0, 0, 0),
        (0.1, 0.1, 0.1),
        4e-3,
        scene.n_ambient,
        species=[Species(ExpressionScalar(rho), k_air, "air")],
    )
)
lens = GrinRodLens.from_focal_length(
    0.1, n0=1.5, radius=12.5e-3, length=0.02, z_entry=0.25, ramp=50e-6, n_ambient=scene.n_ambient
)
scene.add(lens.component())
rays = collimated_beam((0, 0, -0.06), (0, 0, 1), width=0.02, n_u=41, aperture="circle")
sensor = Detector((0, 0, 0.36), (0, 0, 1), 0.01, 0.01, pixels=(64, 64))
result = trace(scene, rays, sensor, TraceOptions(wavelength=lam), checkpoints=[0.1, 0.2])
print(result.report)  # validity summary and verdict
image = sensor.image(result.hits)  # summed ray power per pixel
```


## The scene editor

Run `uv run grinray serve`, then open http://127.0.0.1:8000
(`?preset=<key>` loads an example). The side view (z across, x up, n − n_amb in
colour) fills the window; below it is the x–y cross-section at the cursor's z.

1. **Start** from an example or one of your saved simulations (top bar).
2. **Edit.** Click a component, the source (green), the sensor (purple) or empty space
   (the ambient medium) to show its parameters in the sidebar. Drag a box to move it, drag
   its edges to resize it; in the cross-section drag in x and y, and drag the dashed line
   to set the y of the side view. A component has a temperature T(x, y, z) and pressure
   p(x, y, z), and its index is either *matter* (one or more species, each a density
   ρ(x, y, z, T, p) in kg/m³ and a specific refraction K(λ, T, p) that **Material…** fills
   from a published formula) or *n directly* (a formula of x, y, z, λ, T, p; **Disperses
   like…** adds a material's dispersion). Every K and n shows the ranges of λ, T and p it
   is valid for as editable chips, and its source. The fill is a copy: a saved simulation
   keeps the formula it was made with until you pick the material again. **Common profiles** in the sidebar
   gives formulas to start from. Errors appear next to the input; the last good preview stays.
   `+ component` adds a box, Delete removes the selection, Ctrl-Z / Ctrl-Shift-Z undo/redo.
3. **Run.** Every wavelength line (⚙ → lines, with **Common lines** such as F/d/C) is
   traced with the same rays. The rays are drawn over the scene (one line: yellow reached
   the sensor, orange left the scene; several lines: each in its colour) with the ray
   counts and validity flags in the top bar; the sensor view shows one line, or all lines
   in colour with each line's spot centroid. Each run is saved to `runs/`. The colour scale follows the selected component, so a weak plume stays visible
   next to glass.
4. **Save** writes `simulations/<name>.json` (asks before overwriting).

For development: `cd web && npm run dev` serves the editor with hot reload on port 5173
and forwards `/api` to `uv run grinray serve`.

**Imaging a phase object.** Tick *object under test* on the component you want to
characterize (a bump, a plume). Every run then traces the same rays twice: with it and
without it (the *reference*). A part that is there in both cases but loaded differently (a
heated lens, a glass plate warmer on one side, a gas column at a different temperature) can instead be compared with its **at-rest state**:
*Give it an at-rest state*, then switch the component to **At rest** and change the fields
that differ (T, p, surfaces, n, …; the spec stores only those, as `reference`). The
reference trace then uses the at-rest component instead of leaving it out, and the run's
workflow says which it was for each component. At-rest errors and warnings carry the path
`components[i].reference.<field>`. The **Sensor** view (top bar) shows the image with the object,
the reference, their difference and the **motion**: how far each part of the pattern moved
on the sensor (mean shift per pixel, plus arrows), which is what background-oriented
schlieren measures. **Stops** (`+ stop`) are thin plates with a transmission T(x, y)
(0…1, x and y from the stop's centre, `step(u)` = 1 where u > 0): an iris, a slit, a knife
edge, an opaque disc or a graded filter (see *Common stops*). Drag a stop in the side view
(z, centre x) or, once selected, in the cross-section (centre x, y); the sensor images
update live without a new run, because a stop never bends a ray. Stops must sit in the
ambient medium, not inside a component. Examples: *Phase object: BOS* and *Phase object:
ambient light, lens and stop* (swap the iris for a knife edge to get schlieren, move the
sensor to get a shadowgraph).

**Files.** A simulation is a JSON *spec* (`grinray.spec.SimulationSpec`, version 3), in SI
units (lengths in metres, wavelengths in metres, T in K, p in Pa). Only version 3 is
read: an older file is refused with its version, and an unknown field is refused by name.
Missing fields take their defaults. `simulations/` and
`runs/` are relative to the project root for the editor and to the current directory for
the command line.

```
simulations/<name>.json            your saved simulations (edit by hand if you like)
runs/<name>/<timestamp>/           one folder per run (git-ignored):
    spec.json  lines.json  summary.json  report.json  workflow.json  image.npy  data.npz
```

`lines.json` lists the wavelength lines; `report.json` and `workflow.json` hold one entry
per line. `data.npz` holds the launch state once, then per line (leading axis) the final
state, the per-ray status, flags, η, Fresnel ratio and drift and checkpoint positions; the
raw sensor hits (position, direction, OPL, power, flags) of all lines are concatenated,
with `hit_line` giving each hit's line. `image.npy` is (line, v, u). The built-in examples are
in `src/grinray/presets/`.

**From the command line** (same files):

```bash
uv run grinray presets                                  # list the examples
uv run grinray new my_plume --preset plume_bos_background   # -> simulations/my_plume.json
uv run grinray run simulations/my_plume.json            # run, print the report, save to runs/
uv run grinray runs                                     # list saved runs
uv run grinray serve                                    # the scene editor
```

**From Python:**

```python
from grinray.runner import run
from grinray.spec import SimulationSpec, load_preset
from grinray.store import save_run, load_run

spec = load_preset("ray_bending_bump")
spec.components[0].n = "1.0 + 0.02*exp(-(x**2 + y**2 + z**2)/(2*0.004**2))"
r = run(spec)  # r.lines: one LineRun per wavelength line
print(r.first.result.report)  # .result is the line's full TraceResult
folder = save_run(r)  # runs/<name>/<timestamp>/
saved = load_run(folder)  # .spec .lines .report .image .data .workflow
```

