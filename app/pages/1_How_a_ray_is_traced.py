import numpy as np
import plotly.graph_objects as go
import streamlit as st
from common import (
    BLUE,
    LAMBDA,
    ORANGE,
    base_layout,
    open_in_simulator,
    ray_polylines,
    render_report,
    render_workflow,
    setup_page,
    show_warnings,
    side_view,
)
from experiments import DEMO_KINDS, ray_demo

setup_page("How a ray is traced")
st.caption("Want to change the parameters and run it yourself?")
cols = st.columns(1)
with cols[0]:
    open_in_simulator(
        "ray_bending_bump", "Open this experiment in the Simulator", key="open_ray_bending_bump"
    )

st.markdown(
    r"""
### The idea in one sentence
Light is slower where n is higher, so a ray **bends toward higher n**. Picture a
wide wheel rolling from pavement into sand at an angle: the side that hits the sand
first slows down and the wheel swings toward the sand.

### The equation
Write the ray's direction as a unit vector $\hat t$ and define the **ray vector**
$\mathbf p = n\,\hat t$ (so $|\mathbf p| = n$). Let $s$ be the distance travelled
along the ray. Then

"""
)
st.latex(
    r"""\frac{d\mathbf r}{ds} = \frac{\mathbf p}{n}, \qquad \frac{d\mathbf p}{ds} = \nabla n, \qquad \frac{d\,\mathrm{OPL}}{ds} = n ."""
)
st.markdown(
    r"""

- The first equation says *move forward along the current direction*.
- The second says *the gradient of n pushes the ray vector toward higher n*. Where n is
  uniform, $\nabla n = 0$ and the ray goes straight.
- The third adds up the **optical path length**: the vacuum-equivalent distance, i.e. how
  much time the trip took.

### How the computer solves it
The tracer advances every ray in small steps with an adaptive Runge–Kutta method
(Dormand–Prince 5(4)). Each step is computed two ways, at 5th and 4th order. The
difference estimates the error: if it's too big the step is redone smaller; if it's
tiny the next step is longer. Three extra rules:

- **Step caps.** Inside a grid field a step is at most half a grid cell; inside a lens
  face at most 1/5 of the face's ramp. Thin structures can't be jumped over.
- **|p| = n repair.** Rounding lets |p| drift slightly away from grinray. After every step the
  drift is recorded (a health diagnostic) and p is rescaled to length n.
- **Landing exactly on the sensor.** When a step would cross the sensor plane, it's
  shortened so that the ray lands exactly on it (important for the path length).
"""
)

st.divider()
st.subheader("Try it: a beam of parallel rays through different media")
c1, c2, c3, c4 = st.columns(4)
kind = c1.selectbox("Medium", DEMO_KINDS)
dn = c2.select_slider(
    "Index change Δn", options=[1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2], value=1e-2,
    help="Peak change of n relative to the surroundings (n = 1).",
)  # fmt: skip
sigma_mm = c3.slider("Width σ (mm)", 1.0, 8.0, 4.0, 0.5, help="Size of the bump or dip.")
n_rays = c4.slider("Number of rays", 5, 31, 15, 2)

scene, rays, result, warns = ray_demo(kind, dn, sigma_mm * 1e-3, n_rays)
lines = ray_polylines(result, rays)
fig = side_view(scene, lines, (-0.012, 0.012), (-0.005, 0.06),
                "Side view: n − 1 (colour) and the rays (orange)", subtract=1.0,
                color_title="n − 1")  # fmt: skip
st.plotly_chart(fig, width="stretch")
st.caption(
    "The coloured region is the grid field; outside it is ambient air-like medium with "
    "n = 1 exactly, where rays are straight. Hover to read values."
)
if kind.startswith("Linear"):
    st.info(
        "A linear gradient doesn't match the ambient n = 1 at the box faces, so the "
        "simulator **blends the faces to ambient** and warns you (below). The rays bend "
        "toward +x (higher n), then run straight once they leave the box.",
        icon="ℹ️",
    )
show_warnings(warns)

hits = result.hits
x0 = rays.origins[hits.ray_index, 0]
angle = np.arctan2(hits.directions[:, 0], hits.directions[:, 2])
straight = 1.0 * np.linalg.norm(hits.positions - rays.origins[hits.ray_index], axis=1)

c1, c2 = st.columns(2)
f1 = go.Figure(go.Scatter(x=x0 * 1e3, y=angle * 1e3, mode="lines+markers",
                          line={"color": BLUE, "width": 2}, marker={"size": 8}))  # fmt: skip
c1.plotly_chart(
    base_layout(f1, "How much each ray was bent", "launch height x (mm)", "exit angle (mrad)", 340),
    width="stretch",
)
c1.markdown(
    "Positive = bent toward +x. A **bump** bends rays toward its centre (a converging lens); "
    "a **dip** bends them away (diverging). The bend is largest at about one σ from the "
    "centre, where the index slope is steepest."
)
delay = (hits.opl - straight) * 1e6
f2 = go.Figure(go.Scatter(x=x0 * 1e3, y=delay, mode="lines+markers",
                          line={"color": ORANGE, "width": 2}, marker={"size": 8}))  # fmt: skip
c2.plotly_chart(
    base_layout(
        f2,
        "Optical path length minus geometric length",
        "launch height x (mm)",
        "OPL − distance (µm)",
        340,
    ),
    width="stretch",
)
c2.markdown(
    "The extra 'time' each ray spent in the region of different n, in micrometres of "
    f"vacuum travel. The largest delay is {np.abs(delay).max():.1f} µm ≈ "
    f"{np.abs(delay).max() * 1e-6 / LAMBDA:.0f} wavelengths ({LAMBDA * 1e9:.0f} nm each), so "
    "this curve is the **wavefront delay** a phase camera would measure. It's stored for "
    "a future interference module."
)

st.markdown(
    f"""
**Integrator statistics for this run:** {result.n_steps.mean():.0f} accepted steps per ray
on average ({result.n_rejected.mean():.1f} rejected and retried). The largest drift of
|p| from n before repair was {result.max_rel_drift.max():.1e} of n.
"""
)
render_report(result.report)

st.divider()
st.subheader("What the simulator did for this run")
render_workflow(result.workflow)
