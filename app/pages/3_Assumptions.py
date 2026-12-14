import streamlit as st
from common import setup_page

setup_page("Assumptions: what the simulator takes for granted")

st.markdown(
    """
Every simulation simplifies reality. This page lists **every** simplification in this
one. For each: what is assumed, what it means in plain words, when it breaks, and
**how the simulator tells you** (a validity check, a warning, or nothing, in which
case it's up to you).
"""
)

ASSUMPTIONS = [
    {
        "title": "Light travels as rays (geometric optics)",
        "plain": "Light is treated as thin pencils that follow a path, like marbles "
        "rolling on a curved surface. Waves, interference and diffraction are ignored "
        "while propagating.",
        "breaks": "When something the light meets is small compared with its wavelength "
        "(0.55 µm), or light has travelled far past a small feature (diffraction spreads "
        "it), or at a focus / caustic (rays predict infinite brightness).",
        "caught": "Checks (a) slow variation, (b) diffraction and (c) ray crossing, "
        "plus the lens diffraction-spot note.",
    },
    {
        "title": "One wavelength per line, no polarisation",
        "plain": "Light is traced at one or more wavelength lines (550 nm by default), each "
        "separately; its polarisation doesn't matter. Every index is taken at the line's "
        "wavelength from its stated formula.",
        "breaks": "White light (colours bend differently: dispersion), or effects that "
        "depend on polarisation (reflections at glancing angles, birefringent crystals).",
        "caught": "A formula used outside its stated wavelength range is flagged per line.",
    },
    {
        "title": "No scattering, no absorption, no reflection",
        "plain": "Each ray keeps its full power from start to finish. Nothing gets lost "
        "or bounced back.",
        "breaks": "Smoke, dust, coloured glass, or sharp glass surfaces (each reflects "
        "about 4% of the light).",
        "caught": "Not checked. The lens faces are smooth ramps, not sharp surfaces, so "
        "there is nothing to reflect from by construction.",
    },
    {
        "title": "The medium is frozen in time",
        "plain": "The plume doesn't move while the light crosses it (a few nanoseconds).",
        "breaks": "Never, for light through gas. It matters for exposure time: a real "
        "camera averages a moving plume over its exposure.",
        "caught": "Not applicable. Time-varying snapshots are planned (one scene per frame).",
    },
    {
        "title": "Lorentz-Lorenz links density and index",
        "plain": "(n² − 1)/(n² + 2) = K·ρ. Each material has one number K (its "
        "specific refraction). Double the gas density, roughly double n − 1.",
        "breaks": "Near phase changes or strong molecular interactions. For air, water "
        "and glass it's excellent. K·ρ ≥ 1 is unphysical.",
        "caught": "K·ρ ≥ 1 raises an error. K is computed from one reference measurement "
        "you provide.",
    },
    {
        "title": "Mixtures add their refractions",
        "plain": "In a gas mixture each component contributes K_i·ρ_i independently.",
        "breaks": "Rarely for gases; can be off for liquid mixtures.",
        "caught": "Not checked.",
    },
    {
        "title": "Ideal gas (in the plume example)",
        "plain": "Density follows ρ = P·M/(R·T): hotter gas at the same pressure is "
        "thinner. Pressure is uniform (101325 Pa).",
        "breaks": "Very high pressures, or flows fast enough to change pressure (compressible flow).",
        "caught": "Not checked; the example's choice, not the simulator's.",
    },
    {
        "title": "Gridded data is smoothed (approximating B-spline)",
        "plain": "The density grid values are used as control points of a smooth curve. "
        "The curve never overshoots the data, but it rounds off detail: at a grid node it "
        "equals (left + 4·centre + right)/6 of the grid values.",
        "breaks": "When the field has structure narrower than about 2 grid cells. That "
        "detail is simply not in the simulation.",
        "caught": "Not checked automatically: refine dx and compare (convergence).",
    },
    {
        "title": "Uniform ambient medium around everything",
        "plain": "Outside the grid box and the lens, the index is one constant (e.g. room "
        "air at 300 K). Rays go perfectly straight there.",
        "breaks": "If the real surroundings aren't uniform (other hot objects, a density "
        "gradient in the room).",
        "caught": "The grid faces are compared with the ambient index (next item).",
    },
    {
        "title": "Grid faces are blended into the ambient medium",
        "plain": "If the grid's edges don't match the ambient index, the edge region is "
        "ramped smoothly to ambient, so light doesn't hit an artificial 'wall'.",
        "breaks": "When real structure reaches the grid edges: the blend alters it. "
        "Make the grid bigger.",
        "caught": "A ValidityWarning is raised when the blend is applied, with the size "
        "of the mismatch; the workflow shows a 'Blend faces to ambient' stage.",
    },
    {
        "title": "Objects don't overlap",
        "plain": "Two components can't occupy the same space; there is ambient medium between.",
        "breaks": "If you need, say, a plume flowing through the lens region.",
        "caught": "Overlap raises an error.",
    },
    {
        "title": "The GRIN lens is ideal and smooth",
        "plain": "Its index drops as n0(1 − g²ρ²/2) away from the axis. Its faces are "
        "short smooth ramps (e.g. 50 µm), not sharp glass surfaces. g is chosen with the "
        "small-angle (paraxial) formula for the requested focal length.",
        "breaks": "A very short ramp approaches a sharp surface (reflections, wave "
        "effects); wide beams show aberrations the paraxial formula ignores.",
        "caught": "Check (a) flags ramps shorter than about 50 wavelengths. Check (b) "
        "can falsely flag rays about 20–160 µm from the axis (it reads the lens-like "
        "phase as a small feature).",
    },
    {
        "title": "Nothing blocks light (no stops)",
        "plain": "Components only bend light. Light passing beside a lens is not blocked "
        "by a mount or housing; it reaches the sensor unfocused.",
        "breaks": "If the real setup has an aperture, mount or camera housing.",
        "caught": "Not checked. Look at the ray paths in the editor.",
    },
    {
        "title": "Paraxial matrices place the sensor",
        "plain": "The 'focus on plane X' helper uses small-angle 2×2 matrices, treats the "
        "ramps as sharp faces and ignores the plume.",
        "breaks": "Large angles, strong aberrations, or a strongly refracting object "
        "between object and lens.",
        "caught": "The GRIN lens page compares it with a full trace: agreement to ~0.2 µm.",
    },
    {
        "title": "Sources sample light on a regular grid",
        "plain": "Rays leave from evenly spaced points and directions, not random ones. "
        "Every ray carries a share of the power (weighted by solid angle).",
        "breaks": "Few rays per pixel give grainy or aliased images (patterns from the "
        "grid itself).",
        "caught": "Check (d): rays per pixel and the noise estimate 1/√N.",
    },
    {
        "title": "The image is ray density",
        "plain": "A pixel's brightness is the sum of the powers of the rays landing in it.",
        "breaks": "Near a focus (true brightness is limited by diffraction) or when "
        "interference matters.",
        "caught": "Checks (c) and (d), and the diffraction-spot note.",
    },
    {
        "title": "The optical axis is z",
        "plain": "Light goes roughly along +z. Checkpoint planes, the crossing check, "
        "the lens and the imaging helper all assume that.",
        "breaks": "Beams travelling sideways.",
        "caught": "Not checked.",
    },
]

for a in ASSUMPTIONS:
    with st.expander(f"**{a['title']}**"):
        st.markdown(f"**In plain words.** {a['plain']}")
        st.markdown(f"**When it breaks.** {a['breaks']}")
        st.markdown(f"**How you'd know.** {a['caught']}")

st.divider()
st.markdown(
    """
### Numerical choices (not physics, but they shape results)
- **Adaptive Runge–Kutta (Dormand–Prince 5(4))**, error kept per unit length so the whole
  path error stays below the tolerances: OPL λ₀/1000, position λ₀/100, direction 1e-9.
  Only the part of the error that changes the ray's *direction* is controlled; the part
  that only changes |p| is removed exactly by the |p| = n repair after each step.
- **Step caps** so thin structures are never skipped: ≤ dx/2 in grids, ≤ l_r/5 in lens ramps.
- **Exact landing** on the sensor plane by root-finding on the step length.

Each run's actual values are on the *Simulation workflow* page.
"""
)
