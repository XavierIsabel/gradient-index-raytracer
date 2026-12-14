"""Streamlit entry point: `uv run --group app streamlit run app/Home.py`."""

import streamlit as st
from common import EDITOR_URL, setup_page

setup_page("grinray: a ray-optics simulator, explained")

st.markdown(
    """
**grinray** follows light rays through air or glass whose **refractive index n** changes
from place to place: a hot plume above a flame, or a lens whose glass is denser in
the middle. It predicts where each ray goes and how long its trip takes, what a
camera sensor would record, and, just as important, **whether the ray picture is
trustworthy for that situation at all.**

This app runs the real simulator. Each page explains one idea in plain language
first, then lets you run it.
"""
)
st.success(
    "**The scene editor runs separately:** start it with `uv run grinray serve`, then open "
    f"{EDITOR_URL}. There you build the scene by dragging components, see n in a side view "
    "and a cross-section, and run it. The pages here explain what the simulator does.",
    icon="🧪",
)
st.link_button("Open the scene editor", EDITOR_URL, type="primary", icon="🧪")

st.header("The pipeline, in one picture")
st.graphviz_chart(
    """
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef4fc",
                    color="#2a78d6", fontname="sans-serif", fontsize=11];
  edge [color="#52514e", fontname="sans-serif", fontsize=10];
  rho  [label="density ρ(r)\\n(kg/m³ on a 3D grid)"];
  n    [label="index n on the grid"];
  spl  [label="smooth n(r), ∇n, Hessian\\n(cubic B-spline)"];
  lens [label="GRIN lens\\n(formula)"];
  sc   [label="Scene\\nambient n everywhere else"];
  src  [label="sources\\n(beam, point, textured plane)"];
  tr   [label="tracer\\nsolves the ray equation\\nstep by step"];
  det  [label="sensor\\nhit position, direction,\\npath length, power"];
  img  [label="image\\n(power per pixel)"];
  chk  [label="validity checks\\n(a) slow variation (b) diffraction\\n(c) ray crossing (d) noise",
        fillcolor="#fdf0e9", color="#eb6834"];
  rep  [label="report + verdict", fillcolor="#fdf0e9", color="#eb6834"];
  rho -> n [label="Lorentz-Lorenz"]; n -> spl; spl -> sc; lens -> sc;
  sc -> tr; src -> tr; tr -> det -> img;
  tr -> chk [style=dashed]; det -> chk [style=dashed]; chk -> rep;
}
"""
)

st.header("Reading order")
st.markdown(
    """
1. **How a ray is traced**: the one equation behind everything, with a live demo of rays
   bending in a bump, a dip and a gradient of n.
2. **Simulation workflow**: pick an experiment and follow its data path stage by stage:
   which model or numerical method ran, with which settings, and what happened. Written by
   the simulator itself, so it always matches the code.
3. **Assumptions**: every simplification the simulator makes, when it breaks, and which
   check catches it.
4. **Validity checks**: the four ways the simulator tells you not to trust a result, each
   with a live demo that triggers it.
5. **GRIN lens**: the analytic gradient-index lens: how its profile focuses light, and the
   paraxial formulas used to place the sensor.
6. **Plume walkthrough**: the hot-air-plume example, one step at a time, with what every
   number and image means.

Every experiment page ends with **"What the simulator did"**: the same self-generated
workflow for that exact run.
"""
)

st.header("Glossary")
terms = {
    "Refractive index n": "How much slower light travels in a material than in vacuum "
    "(speed = c/n). Air ≈ 1.0003, water 1.333, glass ≈ 1.5. Denser gas has higher n; hot "
    "air is thinner, so its n is lower.",
    "Ray": "The path of a thin pencil of light. Valid when everything the light meets "
    "varies slowly compared with its wavelength (0.55 µm here).",
    "Ray vector p": "Direction of travel multiplied by n, so |p| = n. The equation of "
    "motion is written for p because then it becomes simply dp/ds = ∇n.",
    "Optical path length (OPL)": "∫ n ds along the ray: the distance light *would* cover in "
    "vacuum in the same time. Differences in OPL between rays are phase differences, "
    "which a future interference module will use.",
    "Ambient medium": "The uniform index everywhere outside the objects (here: room air). "
    "Rays travel in straight lines there.",
    "Grid field": "An index map sampled on a regular 3D grid (e.g. from a density field), "
    "smoothed by a cubic B-spline.",
    "GRIN lens": "Gradient-index lens: flat glass rod whose index falls off from the axis, "
    "so it bends light without curved surfaces.",
    "Detector / sensor": "A plane with pixels. Each arriving ray adds its power to the pixel "
    "it lands in.",
    "Checkpoint plane": "A plane z = const where ray positions are recorded without stopping "
    "the rays. Used to detect rays crossing each other.",
    "Flag / ValidityWarning": "The simulator's way of saying 'this ray/result relies on an "
    "assumption that fails here'. Flags are stored per ray; the report summarises them.",
}
for term, meaning in terms.items():
    st.markdown(f"**{term}**: {meaning}")

st.header("Units and conventions")
st.markdown(
    """
- SI units everywhere (metres, kg/m³, kelvin). Plots often show millimetres or micrometres
  for readability; axis labels always say which.
- Light travels along **+z**. Side views show z horizontally and x vertically.
- Wavelength λ₀ = 550 nm (green) unless stated.
"""
)
