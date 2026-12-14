import numpy as np
import plotly.graph_objects as go
import streamlit as st
from common import (
    BLUE,
    DIV_SCALE,
    GRAY_SCALE,
    INK_2,
    MUTED,
    ORANGE,
    SEQ_SCALE,
    SEQ_SCALE_REV,
    VIOLET,
    base_layout,
    open_in_simulator,
    render_report,
    render_workflow,
    setup_page,
    side_view,
)
from experiments import (
    per_point_displacement,
    plume_deflection,
    plume_example,
    plume_run,
    plume_scene,
)

setup_page("Plume walkthrough: what the example does, and how to read it")
st.caption("Want to change the parameters and run it yourself?")
cols = st.columns(2)
with cols[0]:
    open_in_simulator(
        "plume_bos_background",
        "Open 'focused on the background' in the Simulator",
        key="open_plume_bos_background",
    )
with cols[1]:
    open_in_simulator(
        "plume_bos_plume_focus",
        "Open 'focused on the plume' in the Simulator",
        key="open_plume_bos_plume_focus",
    )
P = plume_example

st.markdown(
    """
**The experiment in one paragraph.** A camera looks at a dotted background through a
region of hot air. Hot air has a slightly lower refractive index than room air, so it
bends light a tiny bit, and the dots behind it appear shifted. Measuring those shifts is a
real technique called **background-oriented schlieren (BOS)**; it is how people visualise
invisible air flows. The example simulates the whole thing: background → hot plume →
lens → sensor. It takes two pictures: one focused on the background, one focused on the
plume.
"""
)

with st.sidebar:
    st.markdown("### Run settings")
    n_dots = st.select_slider("Background points per side", [16, 24, 32, 48, 64], value=24,
                              help="Each point sends 13 rays. 24 → 7.5k rays (~15 s per run); "
                              "64 is the full example (~90 s per run).")  # fmt: skip
    pixels = st.select_slider("Sensor pixels per side", [32, 48, 96, 128], value=96)

scene, empty, lens = plume_scene()
z_img_bg = lens.image_plane_z(P.Z_BACKGROUND)
z_img_pl = lens.image_plane_z(0.0)

# --- step 1 -----------------------------------------------------------------------------
st.header("Step 1 · The layout")
fig = go.Figure()


def box(x0, x1, y0, y1, color, name, opacity=0.25):
    fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, line={"color": color},
                  fillcolor=color, opacity=opacity)  # fmt: skip
    fig.add_annotation(x=(x0 + x1) / 2, y=y1, text=name, showarrow=False, yshift=12,
                       font={"color": INK_2, "size": 12})  # fmt: skip


half_bg = P.BACKGROUND_WIDTH / 2 * 100
box(P.Z_BACKGROUND * 100 - 0.3, P.Z_BACKGROUND * 100, -half_bg, half_bg, INK_2,
    "dotted background")  # fmt: skip
box(-5, 5, -5, 5, ORANGE, "hot plume (10 cm grid)", 0.18)
fig.add_shape(type="circle", x0=-1.5, x1=1.5, y0=-1.5, y1=1.5, line={"color": ORANGE},
              fillcolor=ORANGE, opacity=0.35)  # fmt: skip
box(lens.z_entry * 100, lens.z_exit * 100, -lens.radius * 100, lens.radius * 100, BLUE,
    "GRIN lens")  # fmt: skip
for z_img, name, color in [(z_img_bg, "sensor A: focused on background", VIOLET),
                           (z_img_pl, "sensor B: focused on plume", "#1baf7a")]:  # fmt: skip
    fig.add_shape(type="line", x0=z_img * 100, x1=z_img * 100, y0=-1.5, y1=1.5,
                  line={"color": color, "width": 3})  # fmt: skip
    fig.add_annotation(x=z_img * 100, y=-1.6 if "A" in name else 1.6, text=name,
                       showarrow=False, yshift=-12 if "A" in name else 12,
                       font={"color": color, "size": 11})  # fmt: skip
for yb in np.linspace(-half_bg * 0.9, half_bg * 0.9, 7):
    fig.add_trace(go.Scatter(x=[P.Z_BACKGROUND * 100, lens.z_entry * 100], y=[yb, 0],
                             mode="lines", line={"color": MUTED, "width": 1, "dash": "dot"},
                             showlegend=False, hoverinfo="skip"))  # fmt: skip
fig.update_yaxes(range=[-8, 8])
st.plotly_chart(base_layout(fig, "Side view (to scale; dotted = central ray of each background "
                            "point, aimed at the lens)", "z (cm)", "x (cm)", 380),
                width="stretch")  # fmt: skip
st.markdown(
    f"""
| Element | Where | Details |
|---|---|---|
| Room air (ambient) | everywhere else | 300 K, 101325 Pa → n = {P.N_AMBIENT:.8f} (from K_air, fitted to n = 1.000293 at 1.225 kg/m³) |
| Dotted background | z = −30 cm | {P.BACKGROUND_WIDTH * 100:.0f} × {P.BACKGROUND_WIDTH * 100:.0f} cm, random dots (30% dark). Each point emits a cone of 13 rays aimed at the lens |
| Hot plume | z = −5 … +5 cm | 10 cm grid, 1 mm spacing. 600 K at the centre, Gaussian with σ = 1.5 cm |
| GRIN lens | z = {lens.z_entry * 100:.0f} … {lens.z_exit * 100:.0f} cm | f = 100 mm, radius 12.5 mm, 50 µm face ramps |
| Sensor A | z = {z_img_bg * 100:.2f} cm | where the lens forms a sharp image of the background (magnification {lens.magnification(P.Z_BACKGROUND):.3f}) |
| Sensor B | z = {z_img_pl * 100:.2f} cm | where the lens forms a sharp image of the plume's centre plane (magnification {lens.magnification(0.0):.3f}) |

The sensor positions come from the paraxial matrices (see *GRIN lens*). The minus signs
mean the image is upside-down, as in any camera.
"""
)

# --- step 2 -----------------------------------------------------------------------------
st.header("Step 2 · The hot plume, from temperature to refractive index")
st.markdown(
    r"""
The chain for every grid node:

1. **Temperature**: $T = 300\,\text{K} + 300\,\text{K}\cdot e^{-r^2/2\sigma^2}$, σ = 1.5 cm.
2. **Density** (ideal gas at constant pressure): $\rho = PM/(RT)$. Hot → thin: at 600 K the
   air is half as dense.
3. **Index** (Lorentz–Lorenz): $n = \sqrt{(1 + 2K\rho)/(1 - K\rho)}$, so
   $n - 1 \approx \tfrac{3}{2}K\rho$ for a gas. Thinner air → n closer to 1.
4. **Smoothing and blending**: the grid becomes a smooth B-spline. Its faces (still 1.2 K
   above ambient at the box edge) are blended to room air, with a warning.

The result: **the plume is a region of slightly *lower* n**, a weak diverging lens.
"""
)
x_rng, z_rng = (-0.05, 0.05), (-0.05, 0.05)
fig = side_view(scene, [], x_rng, z_rng, "n − n_ambient in the plane y = 0 (parts per million)",
                subtract=P.N_AMBIENT, color_title="n − n_amb", scale=1e3)  # fmt: skip
fig.data[0].z = fig.data[0].z * 1e6
fig.data[0].colorbar.title = "ppm"
fig.data[0].colorscale = SEQ_SCALE_REV  # most negative (plume centre) darkest
st.plotly_chart(fig, width="stretch")
n_min = scene.n(np.zeros((1, 3)))[0]
st.markdown(
    f"""
At the centre n − n_amb = **{(n_min - P.N_AMBIENT) * 1e6:.0f} ppm**
(n = {n_min:.8f} vs {P.N_AMBIENT:.8f}). That's a change of 1.4 parts in 10,000: tiny,
but enough to bend light measurably.
"""
)

# --- step 3 -----------------------------------------------------------------------------
st.header("Step 3 · How much does the plume bend a ray?")
rays_d, res_d, _ = plume_deflection()
hits = res_d.hits
x0 = rays_d.origins[hits.ray_index, 0]
theta = np.arctan2(hits.directions[:, 0], hits.directions[:, 2])
fig = go.Figure(go.Scatter(x=x0 * 100, y=theta * 1e6, mode="lines+markers",
                           line={"color": BLUE, "width": 2}, marker={"size": 5},
                           name="deflection"))  # fmt: skip
fig.add_hline(y=0, line={"color": MUTED, "width": 1})
blend_start = P.CUBE / 2 - 6 * P.DX  # 2 dx fixed + 4 dx ramp (Scene defaults)
for side in (-1, 1):
    fig.add_vrect(x0=side * blend_start * 100, x1=side * P.CUBE / 2 * 100, fillcolor=MUTED,
                  opacity=0.15, line_width=0)  # fmt: skip
fig.add_annotation(x=blend_start * 100, y=0, text="blend zone", showarrow=False,
                   xanchor="left", yshift=-12, font={"color": INK_2, "size": 11})  # fmt: skip
st.plotly_chart(base_layout(fig, "Bending angle after crossing the plume (parallel rays at y = 0)",
                            "height where the ray crosses the plume, x (cm)",
                            "bending angle (µrad)", 340), width="stretch")  # fmt: skip
th_max = np.abs(theta).max()
x_peak = abs(x0[np.argmax(np.abs(theta))])
shift_bg = th_max * abs(P.Z_BACKGROUND)
m_bg = abs(lens.magnification(P.Z_BACKGROUND))
pix_um = abs(lens.magnification(P.Z_BACKGROUND)) * P.BACKGROUND_WIDTH / pixels * 1e6
st.markdown(
    f"""
Rays bend **away from the centre** (positive angle for x > 0): lower n in the middle, so
the plume diverges light. The strongest bending, **{th_max * 1e6:.0f} µrad**
({np.degrees(th_max) * 3600:.0f} arc-seconds), happens **{x_peak * 100:.1f} cm** from the axis,
where the index slope is steepest. That's a bit farther out than the temperature's
σ = 1.5 cm, because density goes as 1/T: the index profile flattens in the 600 K core,
which pushes its steepest slope outward.

The grey bands mark the **blend zone**: the last 6 mm of the grid, where its values were
ramped to room air (see *Assumptions*). The small hook there is that blending, not the
plume. It's a reminder to make grids big enough that the blend doesn't touch real
structure.

**What that means for the camera.** Seen through the plume, a background dot 30 cm behind
it appears shifted by about bending × distance = {th_max * 1e6:.0f} µrad × 0.30 m ≈
**{shift_bg * 1e6:.0f} µm** on the background. The lens shrinks that by
{m_bg:.3f}, so on the sensor it's about **{shift_bg * m_bg * 1e6:.0f} µm**.

A sensor pixel here is **{pix_um:.0f} µm** wide. **The whole effect is about
{shift_bg * m_bg * 1e6 / pix_um:.2f} of a pixel.** That's why the raw images and their
difference look almost like noise: a dot moving by a small fraction of a pixel barely
changes any pixel's brightness, except where a dot happens to sit on a pixel edge. Real
BOS software measures dot positions to sub-pixel precision, and so does the next step.
"""
)

# --- step 4 -----------------------------------------------------------------------------
st.header("Step 4 · Picture A: focused on the background")
with st.spinner("Tracing (cached after the first run)…"):
    rays, pattern, det_a, res_a, warn_a = plume_run(n_dots, "background", True, pixels)
    _, _, _, ref_a, _ = plume_run(n_dots, "background", False, pixels)
img_a, img_ref_a = det_a.image(res_a.hits), det_a.image(ref_a.hits)
ext = np.array(det_a.extent) * 1e3

c1, c2, c3 = st.columns(3)
for col, img, title, scale in [
    (c1, pattern.T, "The background pattern (source)", GRAY_SCALE),
    (c2, img_a, "Sensor A image, with plume", GRAY_SCALE),
    (c3, img_a - img_ref_a, "With minus without plume", DIV_SCALE),
]:
    vmax = np.abs(img).max() or 1.0
    f = go.Figure(go.Heatmap(z=img, colorscale=scale, showscale=False,
                             zmin=-vmax if scale is DIV_SCALE else None,
                             zmax=vmax if scale is DIV_SCALE else None))  # fmt: skip
    f.update_yaxes(scaleanchor="x", showticklabels=False)
    f.update_xaxes(showticklabels=False)
    col.plotly_chart(base_layout(f, title, "", "", 330), width="stretch",
                     config={"displayModeBar": False})  # fmt: skip
st.markdown(
    """
The middle image is the dot pattern as the camera sees it: upside-down and mirrored
(magnification −0.22), sampled by the rays and pixels. The difference image on the right
is sparse and speckled for the reason given in step 3: the shifts are sub-pixel.

**The real signal is the displacement of each dot.** For every background point the
simulator knows exactly where its rays landed, with and without the plume. The average
landing position is the dot's image centre; the difference is the dot's apparent shift:
"""
)
keys, shift = per_point_displacement(rays, res_a.hits, ref_a.hits)


def displacement_figure(keys, shift, title):
    n = keys.max(axis=0) + 1
    mag = np.full((n[1], n[0]), np.nan)
    mag[keys[:, 1], keys[:, 0]] = np.linalg.norm(shift, axis=1) * 1e6
    coords = (np.arange(n[0]) + 0.5) / n[0] * P.BACKGROUND_WIDTH * 100 - P.BACKGROUND_WIDTH * 50
    f = go.Figure(go.Heatmap(x=coords, y=coords, z=mag, colorscale=SEQ_SCALE,
                             colorbar={"title": "shift on sensor (µm)"},
                             hovertemplate="background x %{x:.1f} cm<br>y %{y:.1f} cm<br>"
                             "shift %{z:.2f} µm<extra></extra>"))  # fmt: skip
    step = max(1, n[0] // 16)
    sel = (keys[:, 0] % step == 0) & (keys[:, 1] % step == 0)
    scale = 0.6 * P.BACKGROUND_WIDTH * 100 / n[0] * step / (np.nanmax(mag) or 1)
    for (i, j), (su, sv) in zip(keys[sel], shift[sel] * 1e6):
        x, y = coords[i], coords[j]
        f.add_trace(go.Scatter(x=[x, x + su * scale], y=[y, y + sv * scale], mode="lines",
                               line={"color": "#0b0b0b", "width": 1.2}, showlegend=False,
                               hoverinfo="skip"))  # fmt: skip
    f.update_yaxes(scaleanchor="x")
    return base_layout(f, title, "background x (cm)", "background y (cm)", 520), np.nanmax(mag)


fig_a, max_a = displacement_figure(keys, shift, "Picture A: apparent shift of each dot")
st.plotly_chart(fig_a, width="stretch")

n_pts = keys.max(axis=0) + 1
bg_xy = ((keys + 0.5) / n_pts - 0.5) * P.BACKGROUND_WIDTH  # background coordinates (m)
r_bg = np.linalg.norm(bg_xy, axis=1)
shift_mag = np.linalg.norm(shift, axis=1)
bins = np.linspace(0, r_bg.max(), 16)
idx = np.digitize(r_bg, bins)
prof = np.array([shift_mag[idx == k].mean() if np.any(idx == k) else np.nan
                 for k in range(1, len(bins))])  # fmt: skip
r_peak_bg = 0.5 * (bins[:-1] + bins[1:])[np.nanargmax(prof)]
to_plume = lens.z_entry / (lens.z_entry - P.Z_BACKGROUND)  # chief ray: background -> lens centre
pos = x0 > 0
r_pred = x0[pos] / to_plume
pred = np.abs(theta[pos]) * abs(P.Z_BACKGROUND) * m_bg

st.markdown(
    f"""
**How to read it.** Each cell of this map is one background point. Its colour is how far
that dot's image moved on the sensor; the black ticks show the direction (in sensor axes,
which are upside-down relative to the background). The shift is zero at the centre (the
line of sight crosses the plume's axis, where the index is flat), grows outward, peaks
about **{r_peak_bg * 100:.1f} cm** from the centre of the background, and then falls
again toward the corners. The line of sight from a background point to the lens crosses
the plume's centre plane at {to_plume:.2f}× its distance from the axis, so the peak
corresponds to rays passing ≈ {r_peak_bg * to_plume * 100:.1f} cm from the plume axis:
exactly where step 3 found the strongest bending. Maximum shift **{max_a:.1f} µm**, i.e.
{max_a / pix_um:.2f} pixel.

**Does the simulation agree with the textbook BOS formula?** The formula says the shift on
the sensor is (bending angle at the plume) × (plume-to-background distance, 0.30 m) ×
|magnification|. Below, each dot's traced shift (dots) is compared with that formula
evaluated with the bending curve of step 3 (line):
"""
)
fig_r = go.Figure()
fig_r.add_trace(go.Scatter(x=r_bg * 100, y=shift_mag * 1e6, mode="markers",
                           marker={"color": BLUE, "size": 5, "opacity": 0.5},
                           name="traced (each background point)"))  # fmt: skip
fig_r.add_trace(go.Scatter(x=x0[pos] / to_plume * 100, y=pred * 1e6, mode="lines",
                           line={"color": ORANGE, "width": 2.5},
                           name="BOS formula: θ · 0.30 m · |M|"))  # fmt: skip
st.plotly_chart(base_layout(fig_r, "Dot shift versus distance from the background centre",
                            "distance from background centre (cm)", "shift on sensor (µm)",
                            380), width="stretch")  # fmt: skip
pred_at = np.interp(r_bg, r_pred, pred, left=np.nan, right=np.nan)
strong = pred_at > 0.3 * np.nanmax(pred_at)
agree = 100 * (1 - np.median(shift_mag[strong] / pred_at[strong]))
st.markdown(
    f"""
The traced shifts follow the formula's shape and are **{agree:.0f}% below it** on average
(where the shift is large). That small gap is the formula's idealisation, not a
simulation error. The formula assumes all the bending happens in one plane, and it
uses the bending curve of step 3, measured with *parallel* rays through the plume's
midplane, while the real lines of sight are slanted and cross the plume at slightly
different distances from its axis. The scatter comes from the plume's 3D shape (lines of
sight at the same radius but different angles) and from averaging over each dot's cone of
rays through the whole lens aperture.

This displacement map *is* the BOS measurement: from it, one can reconstruct the density
field of the plume.
"""
)

# --- step 5 -----------------------------------------------------------------------------
st.header("Step 5 · Picture B: focused on the plume, and why it nearly vanishes")
with st.spinner("Tracing (cached after the first run)…"):
    _, _, det_b, res_b, warn_b = plume_run(n_dots, "plume", True, pixels)
    _, _, _, ref_b, _ = plume_run(n_dots, "plume", False, pixels)
keys_b, shift_b = per_point_displacement(rays, res_b.hits, ref_b.hits)
fig_b, max_b = displacement_figure(keys_b, shift_b,
                                   "Picture B: apparent shift of each background point's blur")  # fmt: skip
st.markdown(
    f"""
The plume is **transparent**: it doesn't absorb or emit light, it only changes directions.
A lens focused on a plane collects every ray that passes through one point of that plane
and brings it back to one image point, **whatever direction the ray has**. So when the
sensor is focused on the plume, a ray bent inside the plume still lands where the point it
passed through is imaged. The bend changes *which* rays arrive, not *where* they arrive.
The picture barely changes.

Only two small leftovers remain: the plume is 10 cm deep, so its front and back are
slightly out of focus; and the bend happens gradually, not exactly at the focused plane.

In picture B the background is out of focus, so each background point becomes a blur
disc. The map below shows how much each blur disc's centre moved: at most
**{max_b:.1f} µm**, versus **{max_a:.1f} µm** in picture A.
"""
)
st.plotly_chart(fig_b, width="stretch")
img_b = det_b.image(res_b.hits)
img_ref_b = det_b.image(ref_b.hits)
lit = img_ref_b > 0
sig_a = np.sqrt(np.mean((img_a - img_ref_a)[img_ref_a > 0] ** 2)) / img_ref_a[img_ref_a > 0].mean()
sig_b = np.sqrt(np.mean((img_b - img_ref_b)[lit] ** 2)) / img_ref_b[lit].mean()
st.markdown(
    f"""
| | Picture A (background focus) | Picture B (plume focus) |
|---|---|---|
| largest dot/blur shift | {max_a:.2f} µm | {max_b:.2f} µm |
| image change, RMS (with − without plume) / mean | {sig_a:.4f} | {sig_b:.4f} |

**This is physics, not a bug:** to see a transparent object with a camera you have to
focus *past* it (on the background: BOS) or use an optical trick (schlieren knife-edge,
phase contrast, shadowgraph).
"""
)

# --- step 6 -----------------------------------------------------------------------------
st.header("Step 6 · Can these results be trusted? The validity reports")
st.markdown(
    """
- **Clipped rays** are the edge rays of each background point's cone that miss the lens
  aperture: expected, and they carry no image information.
- **Slow variation (a)** stays below the limit: η peaks in the 50 µm lens faces (≈ 0.007).
- **Diffraction (b)**: the plume's features are centimetres wide; their Fresnel distance
  (w²/λ₀) is hundreds of metres, so the ratio is tiny.
- **Crossings (c)**: checked on planes between plume and lens. The plume is far too weak
  to make rays from one background point cross, so nothing is flagged.
- **Noise (d)** is flagged: with a few rays per pixel, the pixel *images* are dominated by
  sampling. The per-dot displacements in steps 4–5 don't suffer from this: they average
  exact ray positions, not pixel counts. Raise the rays or lower the pixels in the sidebar
  to see the verdict change.
"""
)
render_report(res_a.report, "Picture A (focused on the background)")
render_report(res_b.report, "Picture B (focused on the plume)")

st.header("Step 7 · Exactly what the simulator did (picture A)")
render_workflow(res_a.workflow)
