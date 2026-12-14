import numpy as np
import plotly.graph_objects as go
import streamlit as st
from common import (
    BLUE,
    MUTED,
    ORANGE,
    base_layout,
    open_in_simulator,
    ray_polylines,
    render_report,
    render_workflow,
    setup_page,
    side_view,
)
from experiments import lens_focus, make_lens, point_imaging

setup_page("The GRIN lens")
st.caption("Want to change the parameters and run it yourself?")
cols = st.columns(2)
with cols[0]:
    open_in_simulator(
        "grin_lens_focus", "Open the lens focus in the Simulator", key="open_grin_lens_focus"
    )
with cols[1]:
    open_in_simulator(
        "grin_lens_imaging", "Open the point imaging in the Simulator", key="open_grin_lens_imaging"
    )

st.markdown(
    r"""
### How a lens with flat faces can focus
An ordinary lens focuses with **curved** surfaces. A gradient-index (GRIN) rod has flat
faces; instead its **glass is denser near the axis**:

"""
)
st.latex(r"""n_\text{rod}(\rho) = n_0\left(1 - \tfrac{g^2\rho^2}{2}\right)""")
st.markdown(
    r"""

with ρ the distance from the axis, $n_0$ the index on the axis and *g* the strength of
the gradient. Rays bend toward higher n, which is always toward the axis, so the
rod behaves like a converging lens. Inside the rod a ray follows a gentle sine wave; a rod
much shorter than that wave's period (2π/g) acts as a thick lens.

**Choosing g.** For a requested focal length *f* and rod length *L*, the simulator solves
the small-angle (paraxial) formula $n_\text{amb}/f = n_0\,g\,\sin(gL)$ for *g*.
The focus then sits $n_\text{amb}/(n_0\,g\,\tan gL)$ behind the exit face (the **back
focal distance**).

**Faces as ramps.** A sharp face would be an interface (reflection, a discontinuity the
ray equation can't handle smoothly). Here each face is a short smooth ramp of length
$l_r$ over which n rises from the ambient value to the rod profile, using the C²
"smoothstep" $6t^5 - 15t^4 + 10t^3$. The shorter the ramp, the closer to a real sharp
face, and the closer the focus is to the textbook formula.
"""
)

c1, c2, c3 = st.columns(3)
ramp_um = c1.select_slider("Ramp length l_r (µm)", [6.25, 25, 100, 400, 1000], value=25)
n_rays = c2.slider("Rays", 5, 31, 15, 2)
max_h = c3.slider("Beam height (fraction of radius a)", 0.1, 0.95, 0.8, 0.05)
scene, rays, result, warns = lens_focus(ramp_um * 1e-6, n_rays, max_h)
lens = make_lens(ramp_um * 1e-6)

lines = ray_polylines(result, rays)
z_end = lens.z_exit + 2 * lens.back_focal_distance
fig = side_view(scene, lines, (-lens.radius * 1.1, lens.radius * 1.1), (-0.002, z_end),
                "Side view: n − 1 and rays (the lens is the coloured band)", subtract=1.0,
                color_title="n − 1")  # fmt: skip
fig.add_vline(x=(lens.z_exit + lens.back_focal_distance) * 1e3,
              line={"color": MUTED, "dash": "dash"}, annotation_text="paraxial focus")  # fmt: skip
st.plotly_chart(fig, width="stretch")

hits = result.hits
h0 = rays.origins[hits.ray_index, 0]
ok = np.abs(h0) > 0  # the axial ray never crosses the axis
hits_x, hits_z = hits.positions[ok, 0], hits.positions[ok, 2]
tan = hits.directions[ok, 0] / hits.directions[ok, 2]
cross = hits_z - hits_x / tan - lens.z_exit
fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=np.abs(h0[ok]) / lens.radius, y=cross * 1e3,
                          mode="markers", marker={"color": BLUE, "size": 9},
                          name="traced axis crossing"))  # fmt: skip
fig2.add_hline(y=lens.back_focal_distance * 1e3, line={"color": ORANGE, "dash": "dash"},
               annotation_text="paraxial 1/(n₀ g tan gL)")  # fmt: skip
st.plotly_chart(base_layout(fig2, "Where each ray crosses the axis",
                            "launch height (fraction of a)", "distance after exit face (mm)",
                            340), width="stretch")  # fmt: skip
st.markdown(
    f"""
- **g = {lens.g:.3f} 1/m**, solved for f = 50 mm (n₀ = 1.5, L = 20 mm, a = 5 mm).
- Rays near the axis cross at the paraxial focus; rays launched higher cross a little
  **earlier**: that's **spherical aberration**, which the small-angle formula ignores.
- Make the ramp longer and the near-axis crossing drifts away from the formula: the
  formula assumes sharp faces. (Test f in the test suite shows the error shrinking in
  proportion to l_r: 6.1 → 1.5 → 0.37 → 0.09 µm.)
- Very short ramps get flagged by check (a) (slow variation); see Validity checks.
- **Diffraction-limited spot** for this lens: λ₀/(2 NA) = {lens.diffraction_spot(550e-9) * 1e6:.2f} µm.
  A ray trace can predict a sharper focus than that. It isn't real.
"""
)

st.divider()
st.subheader("Imaging a point: where to put the sensor")
st.markdown(
    r"""
To focus a camera on a plane, the simulator uses **paraxial 2×2 ray-transfer matrices**.
A ray is described by its height *y* and "reduced angle" *n·dy/dz*. Free space of length
*d* is $\begin{pmatrix}1 & d/n\\0 & 1\end{pmatrix}$, the rod is
$\begin{pmatrix}\cos gL & \sin gL/(n_0 g)\\ -n_0 g\sin gL & \cos gL\end{pmatrix}$ (the
ramps treated as sharp faces). Multiplying object-distance × rod × image-distance and
requiring that all rays from one object point meet again gives the image distance and
the magnification. `Detector.at_image_of(lens, z_object, …)` places the sensor there.

Below, a point on the axis sends a cone of rays through the lens. The sensor is placed
by the matrices; the full ray trace shows whether the rays really meet there.
"""
)
dist_mm = st.slider("Object distance before the lens (mm)", 60, 400, 150, 10)
scene_i, rays_i, res_i, warns_i, lens_i, z_obj = point_imaging(dist_mm * 1e-3, 25e-6)
lines_i = ray_polylines(res_i, rays_i)
lines_i = [ln for ln, ok in zip(lines_i, np.abs(rays_i.directions[:, 1]) < 1e-12) if ok]
det_z = res_i.hits.positions[0, 2]
fig3 = side_view(scene_i, lines_i, (-lens_i.radius * 1.1, lens_i.radius * 1.1),
                 (z_obj, det_z + 0.002), "Point source → lens → sensor at the predicted image",
                 subtract=1.0, color_title="n − 1")  # fmt: skip
fig3.add_vline(x=det_z * 1e3, line={"color": MUTED, "dash": "dash"},
               annotation_text="sensor")  # fmt: skip
st.plotly_chart(fig3, width="stretch")
spread = np.linalg.norm(res_i.hits.positions[:, :2], axis=1)
st.markdown(
    f"""
- Paraxial image at z = **{lens_i.image_plane_z(z_obj) * 1e3:.3f} mm**, magnification
  **{lens_i.magnification(z_obj):.3f}** (negative = upside-down image).
- On the sensor the rays land within **{spread.max() * 1e6:.1f} µm** of the axis
  (RMS {np.sqrt(np.mean(spread**2)) * 1e6:.2f} µm). The residual blur is spherical
  aberration of the wide cone used here (up to 80% of the aperture). Test g checks the
  small-angle limit: agreement to 0.2 µm.
"""
)
render_report(res_i.report, "Validity report (imaging run)")
with st.expander("What the simulator did for the imaging run (workflow)"):
    render_workflow(res_i.workflow)
