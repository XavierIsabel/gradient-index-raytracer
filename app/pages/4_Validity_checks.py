import numpy as np
import plotly.graph_objects as go
import streamlit as st
from common import (
    BLUE,
    GRAY_SCALE,
    LAMBDA,
    MUTED,
    ORANGE,
    RED,
    base_layout,
    open_in_simulator,
    render_report,
    setup_page,
    show_warnings,
)
from experiments import bump, lens_beam, make_lens, noise_demo

from grinray.validity import _diagonals, _quad_corners

setup_page("Validity checks: when not to trust a result")
st.caption("Want to change the parameters and run it yourself?")
cols = st.columns(1)
with cols[0]:
    open_in_simulator(
        "small_feature_diffraction",
        "Open the 5 µm bump case in the Simulator",
        key="open_small_feature_diffraction",
    )

st.markdown(
    """
The guiding principle: **a wrong answer must never look as confident as a right one.**
So along every ray the simulator measures whether its own assumptions hold, flags the
rays where they don't, and gives each run a verdict. There are four checks, plus a
note on lens diffraction. Each section explains one check and lets you trigger it.
"""
)

tab_a, tab_b, tab_c, tab_d = st.tabs(
    ["(a) Slow variation", "(b) Diffraction", "(c) Ray crossing", "(d) Ray-count noise"]
)

# --- (a) --------------------------------------------------------------------------------
with tab_a:
    st.markdown(
        r"""
**Question:** does the index change noticeably *within one wavelength*?

Rays are the short-wavelength limit of waves. They're valid only if n barely changes
over one wavelength. The simulator computes at every step

"""
    )
    st.latex(r"""\eta = \frac{\lambda_0}{n}\,\frac{|\nabla n|}{n}""")
    st.markdown(
        r"""

(relative change of n across one wavelength) and flags a ray whose largest η exceeds
**0.01**. Above that, part of the light is reflected and wave effects appear.

**Demo:** the entry face of a GRIN lens (n goes 1.0 → 1.5) is a smooth ramp. Shorten the
ramp and watch η rise.
"""
    )
    ramp_um = st.select_slider(
        "Ramp length l_r (µm)", options=[1, 2, 5, 10, 20, 25, 50, 100, 200, 500], value=50
    )
    lens = make_lens(ramp_um * 1e-6)
    z = np.linspace(lens.z_start, lens.z_entry + 0.5 * lens.ramp, 400)
    pts = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])
    n, g, _ = lens.component().evaluate(pts)
    eta = LAMBDA * np.linalg.norm(g, axis=1) / n**2
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=(z - lens.z_entry) * 1e6, y=eta, name="η along the axis",
                             line={"color": BLUE, "width": 2}))  # fmt: skip
    fig.add_hline(y=0.01, line={"color": RED, "dash": "dash", "width": 1.5},
                  annotation_text="limit 0.01", annotation_position="top left")  # fmt: skip
    st.plotly_chart(base_layout(fig, "η across the lens entry face",
                                "position relative to the face (µm)", "η", 340),
                    width="stretch")  # fmt: skip
    verdict = "⚠️ **flagged**" if eta.max() > 0.01 else "✅ fine"
    st.markdown(
        f"Peak η = **{eta.max():.4f}** → {verdict}. The ramp is {ramp_um} µm = "
        f"{ramp_um * 1e-6 / LAMBDA:.0f} wavelengths long. Rule of thumb: this lens needs a ramp "
        "of roughly 50 wavelengths (≈ 30 µm) or more for rays to be valid there."
    )

# --- (b) --------------------------------------------------------------------------------
with tab_b:
    st.markdown(
        r"""
**Question:** did the ray travel so far past a *small* feature that diffraction from it
would have spread the light?

**Intuition.** A feature of size *w* acts a bit like a slit: it spreads light over an
angle of about λ₀/*w*. After a distance *D* that spread covers λ₀*D*/*w*. Once that's
bigger than the feature itself (*D* > *w*²/λ₀, the **Fresnel distance**), the ray
picture of what the feature did is no longer reliable.

**What the simulator measures.** For each stretch of gridded medium a ray crosses, it
adds up the sideways index gradient $G=\int\nabla_\perp n\,ds$ and the sideways
curvature $H=\int P\,\mathrm{Hess}(n)\,P\,ds$, then estimates the feature size
$w = |G|/\lVert H\rVert$. Features that barely change the phase
($2\pi|G|w/\lambda_0 < 0.1$ rad) are ignored. The ray is flagged if it travelled farther
than $w^2/\lambda_0$ after the most restrictive feature.

Integrating along the ray matters: a thin, flat ramp crossed at an angle (like a lens
face) looks tiny locally, but it only *refracts*. Its integrated curvature is zero, so it
is correctly not counted. Lenses are excluded altogether (their diffraction is the
spot-size note instead).

**Demo:** a Gaussian bump of index +0.01 and width σ, with a sensor at distance *D*.
"""
    )
    c1, c2 = st.columns(2)
    sigma_um = c1.select_slider(
        "Bump width σ (µm)", options=[2, 5, 10, 20, 50, 100, 200, 500, 1000, 5000], value=5
    )
    dist_mm = c2.select_slider(
        "Sensor distance D (mm)", options=[0.1, 0.3, 1, 3, 10, 30, 100], value=1
    )
    scene, beam, result, warns = bump(sigma_um * 1e-6, 0.01, dist_mm * 1e-3)
    fresnel = (sigma_um * 1e-6) ** 2 / LAMBDA
    st.markdown(
        f"Fresnel distance of a σ = {sigma_um} µm feature ≈ σ²/λ₀ = **{fresnel * 1e3:.3g} mm**; "
        f"the sensor is **{dist_mm} mm** away."
    )
    rep = result.report
    col1, col2, col3 = st.columns(3)
    col1.metric("rays flagged (diffraction)", f"{rep.n_diffraction} / {rep.n_rays}")
    col2.metric("max distance / Fresnel distance", f"{rep.max_fresnel_ratio:.3g}")
    col3.metric("max η", f"{rep.max_eta:.2e}")
    show_warnings(warns)

# --- (c) --------------------------------------------------------------------------------
with tab_c:
    st.markdown(
        r"""
**Question:** did neighbouring rays cross each other (a focus or caustic)?

Brightness in a ray picture comes from how densely rays are packed. Where they converge
to a point, the ray model predicts infinite brightness, which diffraction prevents in
reality. So the simulator watches **quads**: four neighbouring rays from the launch
grid. It records their positions on **checkpoint planes** (z = const) and compares each
quad's shape from one plane to the next through the 2×2 map *J* that takes one shape to
the next:

- **det J < 0**: the quad turned inside-out, i.e. one axis flipped (its signed area
  changed sign). Rays crossed in between.
- **trace J < 0 with det J > 0**: *both* axes flipped. That's what a round focus does:
  the quad is turned by 180°, its area keeps its sign, and a pure area test would miss it.
- **area below 1% of its starting value**: a caustic.

**Demo:** a 9 × 9 parallel beam focused by the GRIN lens, sampled on 60 planes behind it.
The curves follow four quads near the middle of the beam.
"""
    )
    scene, beam, result, warns = lens_beam()
    corners = _quad_corners(beam.grid_index, beam.quad_axes, len(beam))
    valid = np.all(corners >= 0, axis=1)
    launch_d = _diagonals(beam.origins[:, :2], corners)
    cps = result.checkpoint_positions
    z = result.checkpoint_z
    area0 = np.linalg.det(launch_d)
    centre = np.argsort(np.linalg.norm(beam.origins[corners[:, 0], :2], axis=1))
    chosen = [q for q in centre if valid[q]][:4]
    fig = go.Figure()
    for j, q in enumerate(chosen):
        d0 = launch_d[q]
        ratio, trace_ = [], []
        for k in range(len(z)):
            dk = _diagonals(cps[k][:, :2], corners[q : q + 1])[0]
            jm = dk @ np.linalg.inv(d0)
            ratio.append(np.linalg.det(jm))
            trace_.append(np.trace(jm) / 2)
        lens = make_lens(25e-6)
        zz = (z - lens.z_exit) * 1e3
        fig.add_trace(go.Scatter(x=zz, y=ratio, name="area ratio (det J)" if j == 0 else None,
                                 showlegend=j == 0, line={"color": BLUE, "width": 2}))  # fmt: skip
        fig.add_trace(go.Scatter(x=zz, y=trace_, name="trace J / 2" if j == 0 else None,
                                 showlegend=j == 0,
                                 line={"color": ORANGE, "width": 2, "dash": "dot"}))  # fmt: skip
    bfd = make_lens(25e-6).back_focal_distance * 1e3
    fig.add_vline(x=bfd, line={"color": MUTED, "dash": "dash"},
                  annotation_text="paraxial focus")  # fmt: skip
    fig.add_hline(y=0, line={"color": MUTED, "width": 1})
    st.plotly_chart(base_layout(fig, "Shape of four central quads relative to launch",
                                "distance behind the lens exit (mm)", "ratio", 380),
                    width="stretch")  # fmt: skip
    st.markdown(
        "The **area ratio** (blue) falls to ~0 at the focus and comes back *positive*: the "
        "image of the quad after the focus is rotated 180°, not mirrored. The **trace** "
        "(orange) goes from +1 to negative through the focus: both axes flipped. That's "
        "what the simulator detects. Result for the whole beam:"
    )
    st.code(str(result.crossing), language=None)

# --- (d) --------------------------------------------------------------------------------
with tab_d:
    st.markdown(
        r"""
**Question:** is the image smooth because of physics, or grainy because of too few rays?

A pixel's brightness is the summed power of the rays that land in it. With *N* rays per
pixel, its value can't be trusted better than about **1/√N** (10 rays → ±30%). The report
gives rays per pixel and that estimate. The verdict warns when the median exceeds 0.1
(fewer than ~100 rays per pixel).

(For the regular ray grids used here the error is really aliasing, i.e. grid patterns,
rather than random noise, but the size estimate is the same.)

**Demo:** a perfectly uniform beam. Physics says the image is flat; anything else is
sampling.
"""
    )
    c1, c2 = st.columns(2)
    n_side = c1.slider("Rays across the beam", 10, 300, 60, 10)
    pixels = c2.slider("Pixels across the sensor", 8, 128, 48, 8)
    scene, beam, result, warns = noise_demo(n_side, pixels)
    det_img = np.histogram2d(
        result.hits.uv[:, 1], result.hits.uv[:, 0], bins=(pixels, pixels),
        range=[[-0.006, 0.006], [-0.006, 0.006]], weights=result.hits.weights,
    )[0]  # fmt: skip
    fig = go.Figure(go.Heatmap(z=det_img, colorscale=GRAY_SCALE,
                               colorbar={"title": "W / pixel"}))  # fmt: skip
    fig.update_yaxes(scaleanchor="x")
    st.plotly_chart(base_layout(fig, "Image of a uniform beam", "pixel", "pixel", 420),
                    width="stretch")  # fmt: skip
    st.markdown(f"**{result.report.pixel_stats}**")
    st.markdown(
        "With few rays per pixel you see the ray grid beating against the pixel grid "
        "(stripes, moiré). That's sampling, not physics."
    )

st.divider()
st.markdown("### How the report shows up")
st.markdown("Every trace ends with a report like this one (here: the last demo):")
render_report(result.report)
