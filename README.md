# How does light bend through hot air and graded glass?

`gradient-index-raytracer`

![Parallel rays curving inside a gradient-index rod and meeting at a focus behind it](docs/figures/grin_lens.png)

Light bends wherever the refractive index changes. In hot air, in a gradient-index lens or in a glass plate heated on one side, the index changes smoothly, so rays follow curves. This simulator traces those curves through any 3D index field you describe, and it tells you when its own answer cannot be trusted.

## What is in it

- **A ray tracer for smooth index fields.** It integrates the ray equation through 3D volumes with an adaptive Runge–Kutta method. Each ray carries its position, its direction and its optical path length.
- **Matter instead of numbers.** A volume can be filled with air, water or glass. The index follows from density through the Lorentz–Lorenz relation, with temperature and pressure fields and published dispersion formulas.
- **Lenses, surfaces and stops.** GRIN rods, curved glass with sharp surfaces (Snell's law and total internal reflection), apertures, slits and knife edges.
- **Sensor images.** Rays land on a pixel sensor. Images are built from ray tubes, so a focus stays finite and a uniform beam gives a uniform image.
- **A validity report with every run.** Each ray carries flags for the places where ray optics breaks down.
- **A scene editor in the browser.** Drag boxes, type formulas for n or T, press Run and see the rays and the sensor image.
- **An explanatory app.** A Streamlit app walks through the physics, the assumptions and each check, with live experiments.

## A wrong answer must never look as confident as a right one

Ray optics is an approximation. It fails when the index changes within a few wavelengths, when a feature is small enough for diffraction to matter, or when rays cross and form caustics. Most ray tracers say nothing in those cases. This one checks every ray for each failure and reports which rays failed and why.

![Rays through a wide and a narrow index bump, blue where ray optics holds and red where the diffraction check fires](docs/figures/validity_flags.png)

Two bumps with the same peak index sit in one beam. Rays through the narrow bump are flagged, because a feature that small spreads light by diffraction and rays do not model that. The two flagged rays near the wide bump's axis are a known false alarm of this heuristic check (see Limits below).

| Check | Fires when |
|---|---|
| a. Slow variation | n changes appreciably within one wavelength |
| b. Diffraction (heuristic) | a feature is narrow enough that diffraction would blur it before the sensor |
| c. Ray crossing and caustics | neighbouring rays swap order or pass through a focus |
| d. Ray-count noise | too few rays reach each pixel for the image to be reliable |
| e. Temperature and pressure ranges | a formula is used outside the range its source states |
| f. Sensor diffraction limit | the traced image detail is finer than the diffraction limit |
| Stop diffraction | an aperture is narrow enough that edge diffraction dominates |

Every formula for n carries its source and its valid range of wavelength, temperature and pressure. Using it outside that range is reported, never done silently. Every run also writes a plain description of what it did, stage by stage. The code generates that description, so it changes when the code does.

## A hot-air plume

![Arrows showing how a 600 K hot-air plume pushes parallel rays outward, magnified 100 times](docs/figures/plume_deflection.png)

Hot air is thinner, so its index is lower and it acts as a weak diverging lens. Here a 10 cm plume peaking at 600 K shifts a grid of parallel rays by up to about 70 µm, 30 cm downstream. Background-oriented schlieren measures this kind of shift. The full example (`examples/hot_air_plume.py`) images a dotted background through the plume with a GRIN lens at two focus settings, and compares each image with the same scene without the plume.

## Quickstart

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). The scene editor also needs Node 22.

```bash
git clone https://github.com/XavierIsabel/gradient-index-raytracer
cd gradient-index-raytracer
uv sync --all-groups --extra server     # library, apps and dev tools
uv run pytest -q                        # the test suite (about two minutes)
uv run grinray presets                  # the built-in example scenes
uv run grinray run grin_lens_focus      # run one, print its validity report, save it to runs/
```

From Python

```python
from grinray.runner import run
from grinray.spec import load_preset

spec = load_preset("ray_bending_bump")
spec.components[0].n = "1.0 + 0.02*exp(-(x**2 + y**2 + z**2)/(2*0.004**2))"
result = run(spec).first.result
print(result.report)                 # the verdict and every check
print(result.workflow.to_text())     # what the run did, in words
```

A lower-level API builds scenes from components, sources and detectors directly. [docs/usage.md](docs/usage.md) covers it, along with the file formats and the command line.

## The scene editor

```bash
cd web && npm install && npm run build && cd ..
uv run grinray serve                    # then open http://127.0.0.1:8000
```

The side view shows the scene with n in colour. Click a box to edit its index, temperature or material. Run traces every wavelength line, and the Sensor view compares the image with and without the object under test. Add `?preset=<key>` to the address to open an example.

## The explanatory app

```bash
uv run --group app streamlit run app/Home.py
```

Its pages explain how a ray is traced and what a run does, list every assumption, demonstrate each validity check live, and walk through the GRIN lens and the plume example.

## Scope

This project was built in 2026 with AI coding agents (Claude Code), directed and reviewed by the author. It is a research tool, not a certified optical design package.

What the tests check (`uv run pytest -s` prints the numbers)

- A uniform medium gives straight rays and the exact optical path length.
- A layered medium conserves the ray momentum along the layers.
- Snell's law holds through smooth ramps and at sharp surfaces. Total internal reflection, a thin plate's sideways shift and a cemented doublet match the textbook formulas.
- A GRIN rod focuses where the paraxial formula predicts, and the error shrinks as its face ramps get thinner. A point source images at the paraxial image plane.
- A thick biconvex lens focuses at the lensmaker's back focal distance. Its chromatic focal shift and a prism's minimum deviation match the formulas at each wavelength line.
- Every catalogue material reproduces printed values from its source.
- A small bump raises the diffraction flag and a large one does not. A focusing lens raises the crossing flag.
- Tightening the tolerances changes the results very little.
- The browser editor and the Python code compute the same sensor images and parse formulas the same way (golden files).

It has not been compared with measurements or with another ray tracer.

**Limits.** Scalar light, one wavelength per traced line, no polarization. No absorption, scattering or Fresnel partial reflection. Interference and diffraction are detected, not modelled. Thermal expansion of geometry is warned about, not applied. Check (b) misreads smooth quadratic profiles near their axis, as in the figure above. The plume example takes about 20 minutes on a laptop. Every assumption is listed in [docs/physics.md](docs/physics.md).

## How it works

The ray state is the position **r**, the ray vector **p** = n·(unit direction) and the optical path length (OPL). With s the arc length

```
dr/ds   = p / n
dp/ds   = ∇n
dOPL/ds = n
```

An embedded Dormand–Prince 5(4) pair integrates all rays at once, each with its own adaptive step. Formulas for n, density, temperature and pressure are differentiated symbolically with SymPy, so ∇n and its Hessian are exact. Gridded data goes through a cubic B-spline. A component either blends into the surrounding medium over a smooth ramp or meets it at a sharp surface, where the tracer applies Snell's law.

[docs/physics.md](docs/physics.md) has the detail. It covers the integrator, Lorentz–Lorenz, the material catalogue and its checks, the thermo-optic models, the equations of state, ray-tube images, every assumption and every check.

## Structure

```
src/grinray/
├── tracer.py     adaptive Dormand–Prince 5(4) tracer, events, checkpoints
├── validity.py   validity flags, diffraction heuristic, ray-crossing analysis, report
├── component.py  Component: a box of matter (species or direct n), smooth or sharp faces
├── materials.py  catalogue of published n(λ, T) formulas with ranges, sources and checks
├── eos.py        equations of state (ideal gas, water, linear expansion)
├── expr.py       user formulas: whitelist, exact symbolic gradient and Hessian
├── spline.py     cubic B-spline for gridded data
├── lens.py       GRIN rod helper (paraxial focal length, image plane)
├── imaging.py    stops, reference comparison, sensor diffraction limit
├── tubes.py      sensor images from ray tubes
├── spec.py       SimulationSpec (JSON), validation, presets
├── build.py      a spec turned into scene, rays, sensor and stops
├── runner.py     run: trace every wavelength line, reference trace, imaging
├── workflow.py   the run's self-description
├── cli.py        the grinray command
├── server/       FastAPI backend of the scene editor
└── presets/      example scenes
web/              the scene editor (Svelte, TypeScript, Vite)
app/              the explanatory Streamlit app
examples/         the hot-air plume example
simulations/      two saved scenes to open in the editor
docs/             physics reference, usage guide, figures and the script that makes them
tests/            unit and physics tests, server tests, browser test (-m e2e)
```

## Development

```bash
uv run pytest -s                              # all tests, printing each physics test's numbers
uv run pytest -m e2e                          # browser test of the editor (needs npm run build and chromium)
cd web && npm test && npm run check && cd ..  # frontend tests and type check
uv run ruff check src tests app examples      # lint
uv run python docs/figures/make_figures.py    # remake the README figures (under a minute)
```

## References

The simulator relies on these published sources. The papers are not included in this repository.

- J. R. Dormand and P. J. Prince, J. Comput. Appl. Math. 6, 19 (1980). The Runge–Kutta pair.
- P. E. Ciddor, Appl. Opt. 35, 1566 (1996). Air.
- E. R. Peck and B. N. Khanna, J. Opt. Soc. Am. 56, 1059 (1966). Nitrogen.
- C. R. Mansfield and E. R. Peck, J. Opt. Soc. Am. 59, 199 (1969). Helium.
- IAPWS R9-97, refractive index of ordinary water substance (1997). Water.
- G. S. Kell, J. Chem. Eng. Data 20, 97 (1975). Density of water.
- SCHOTT optical glass data sheets (N-BK7, F2) and Technical Information TIE-19 (2023). Glass and its temperature dependence.
- I. H. Malitson, J. Opt. Soc. Am. 55, 1205 (1965). Fused silica.
- G. W. Waxler and G. W. Cleek, J. Res. NBS 77A, 755 (1973). Fused silica versus temperature.
- D. B. Leviton and B. J. Frey (2006), arXiv:0805.0091. Fused silica dn/dT, used as a check.
- T. Toyoda and M. Yabe, J. Phys. D 16, L97 (1983). Fused silica dn/dT, used as a check.
- I. H. Malitson, Appl. Opt. 2, 1103 (1963). Calcium fluoride.
- I. H. Malitson and M. J. Dodge, J. Opt. Soc. Am. 62, 1405 (1972). Sapphire.
- Lange and Duncan, Johns Hopkins APL Tech. Dig. 14(1), 12 (1993). Sapphire dn/dT.
- N. Sultanova, S. Kasarova and I. Nikolov, Acta Phys. Pol. A 116, 585 (2009). PMMA, polycarbonate, polystyrene.

## License

MIT. Copyright (c) 2026 Xavier Isabel. See [LICENSE](LICENSE).
