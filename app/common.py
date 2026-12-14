"""Shared helpers for the Streamlit app: colours, tracing, plots, report rendering."""

from __future__ import annotations

import warnings

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from grinray import Scene, TraceResult, ValidityWarning, trace

LAMBDA = 550e-9

# Reference data-viz palette (validated): categorical slots in fixed order.
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
MAGENTA, GREEN, VIOLET, RED = "#e87ba4", "#008300", "#4a3aa7", "#e34948"
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"

SEQUENTIAL = [  # one hue (blue), light -> dark
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
    "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
]  # fmt: skip
SEQ_SCALE = [[i / (len(SEQUENTIAL) - 1), c] for i, c in enumerate(SEQUENTIAL)]
SEQ_SCALE_REV = [[i / (len(SEQUENTIAL) - 1), c] for i, c in enumerate(SEQUENTIAL[::-1])]
DIV_SCALE = [[0.0, "#184f95"], [0.25, "#6da7ec"], [0.5, "#f0efec"], [0.75, "#ec8b8a"],
             [1.0, "#b8302f"]]  # fmt: skip
GRAY_SCALE = [[0.0, "#0b0b0b"], [1.0, "#fcfcfb"]]


def setup_page(title: str, icon: str = "🔦") -> None:
    st.set_page_config(page_title=f"{title} · grinray", page_icon=icon, layout="wide")
    st.title(title)


def run_trace(scene: Scene, rays, detector=None, options=None, checkpoints=None):
    """Trace and capture validity warnings instead of printing them."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ValidityWarning)
        result = trace(scene, rays, detector, options, checkpoints)
    return result, [str(w.message) for w in caught]


def add_quietly(scene: Scene, component):
    """Add a component; return any blending warning as text."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ValidityWarning)
        scene.add(component)
    return [str(w.message) for w in caught]


def show_warnings(messages: list[str], context: str = "") -> None:
    for m in messages:
        st.warning(f"**ValidityWarning{context}:** {m}", icon="⚠️")


def base_layout(fig: go.Figure, title: str, x_title: str, y_title: str, height=420):
    fig.update_layout(
        title={"text": title, "font": {"size": 15}},
        height=height,
        margin={"l": 60, "r": 20, "t": 50, "b": 50},
        hovermode="closest",
        legend={
            "x": 1,
            "xanchor": "right",
            "y": 1,
            "yanchor": "top",
            "bgcolor": "rgba(252,252,251,0.8)",
        },
    )
    fig.update_xaxes(title_text=x_title, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(title_text=y_title, gridcolor=GRID, zeroline=False)
    return fig


def xz_slice(scene: Scene, x_range, z_range, nx=160, nz=320, y=0.0):
    """n on the plane y = const, as (x, z, n[x, z])."""
    x = np.linspace(*x_range, nx)
    z = np.linspace(*z_range, nz)
    xx, zz = np.meshgrid(x, z, indexing="ij")
    pts = np.column_stack([xx.ravel(), np.full(xx.size, y), zz.ravel()])
    return x, z, scene.n(pts).reshape(nx, nz)


def ray_polylines(result: TraceResult, rays) -> list[np.ndarray]:
    """Per ray: launch point, every checkpoint it reached, final point; (K, 3) arrays."""
    lines = []
    for i in range(len(rays)):
        pts = [rays.origins[i]]
        cp = result.checkpoint_positions[:, i]
        pts += [p for p in cp if np.all(np.isfinite(p))]
        pts.append(result.positions[i])
        arr = np.array(pts)
        lines.append(arr[np.argsort(arr[:, 2], kind="stable")])
    return lines


def side_view(
    scene: Scene,
    lines,
    x_range,
    z_range,
    title,
    subtract=None,
    color_title="n",
    scale=1e3,
    ray_color=ORANGE,
    ray_names=None,
    height=440,
):
    """Heatmap of n (or n - subtract) on y = 0, with ray paths drawn on top (x vs z)."""
    x, z, n = xz_slice(scene, x_range, z_range)
    values = n - subtract if subtract is not None else n
    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=z * scale, y=x * scale, z=values, colorscale=SEQ_SCALE,
            colorbar={"title": color_title, "thickness": 12},
            hovertemplate="z %{x:.2f} mm<br>x %{y:.2f} mm<br>" + color_title
            + " %{z:.3e}<extra></extra>",
        )
    )  # fmt: skip
    for k, line in enumerate(lines):
        fig.add_trace(
            go.Scatter(
                x=line[:, 2] * scale, y=line[:, 0] * scale, mode="lines",
                line={"color": ray_color, "width": 1.6},
                name=ray_names[k] if ray_names else "ray",
                showlegend=bool(ray_names) or k == 0,
                hovertemplate="z %{x:.3f} mm<br>x %{y:.4f} mm<extra>ray</extra>",
            )
        )  # fmt: skip
    fig.update_xaxes(range=[z_range[0] * scale, z_range[1] * scale])
    fig.update_yaxes(range=[x_range[0] * scale, x_range[1] * scale])
    return base_layout(fig, title, "z (mm), the direction light travels", "x (mm)", height)


# --- validity report --------------------------------------------------------------


def _status(ok: bool | None) -> str:
    return "—" if ok is None else ("✅ pass" if ok else "⚠️ flagged")


def render_report(report, title="Validity report") -> None:
    """The validity report as a table with a plain-language meaning per line.

    Accepts a ``ValidityReport`` or its ``to_dict()`` form (what saved runs store).
    """
    r = report if isinstance(report, dict) else report.to_dict()
    st.markdown(f"#### {title}")
    counts = {k.lower(): v for k, v in r["status_counts"].items() if v}
    st.markdown(
        "**Ray fates:** "
        + ", ".join(f"{v} {k}" for k, v in counts.items())
        + ". *detected* = reached the sensor; "
        "*exited* = left the scene; *failed* = integrator step underflow."
    )
    crossing = r["crossing"]
    stats = r["pixel_stats"]
    rows = [
        (
            "‖p‖ drift (numerics)",
            f"max {r['max_rel_drift']:.1e} of n",
            None,
            (
                "How far the integrator let the ray vector's length wander from n before it was "
                "snapped back. Tiny values mean the numerics are healthy."
            ),
        ),
        (
            "a. slow variation",
            f"max η = {r['max_eta']:.2e} (limit {r['eta_max']})",
            r["n_slow_variation"] == 0,
            (
                "Does n change noticeably within one wavelength anywhere along a ray? If yes, "
                "rays are the wrong model there (waves reflect/diffract)."
            ),
        ),
        (
            "b. diffraction",
            f"max distance/Fresnel = {r['max_fresnel_ratio']:.2e}",
            r["n_diffraction"] == 0,
            (
                "Did a ray travel so far past a small index feature that the feature's "
                "diffraction would have spread the light more than the ray model predicts?"
            ),
        ),
        (
            "c. ray crossing",
            "not run" if crossing is None else f"{crossing['crossing_quads']} quads",
            None if crossing is None else crossing["crossing_rays"] == 0,
            (
                "Did neighbouring rays swap order (a focus between two checkpoint planes)? "
                "Brightness from ray density is unreliable near a focus."
            ),
        ),
        (
            "c. caustic",
            "not run" if crossing is None else f"{crossing['caustic_quads']} quads",
            None if crossing is None else crossing["caustic_rays"] == 0,
            "Did a patch of rays shrink to under 1% of its starting area (a caustic)?",
        ),
        (
            "d. ray-count noise",
            "no detector"
            if stats is None
            else f"{stats['mean_rays_per_lit_pixel']:.1f} rays/pixel, median noise "
            f"{stats['median_relative_noise']:.2f}",
            None if stats is None else stats["median_relative_noise"] <= r["noise_max"],
            (
                "Pixel brightness is a count of rays. With few rays per pixel, the image "
                "fluctuates because of sampling, not physics."
            ),
        ),
    ]
    table = "| check | result | status | what it asks |\n|---|---|---|---|\n"
    cells = [
        [str(c).replace("|", "\\|") for c in (row[0], row[1], _status(row[2]), row[3])]
        for row in rows
    ]
    table += "\n".join("| " + " | ".join(c) + " |" for c in cells)
    st.markdown(table)
    for note in r["lens_notes"]:
        st.info(note, icon="🔍")
    problems = r["problems"]
    if problems:
        st.warning("**Verdict:** " + "; ".join(problems), icon="⚠️")
    else:
        st.success("**Verdict:** all checks passed", icon="✅")


# --- workflow --------------------------------------------------------------------

KIND_LEGEND = (
    "Box colours: **grey** = input you provide · **blue** = physical model · "
    "**green** = numerical method · **violet** = output · **orange** = validity checks · "
    "**red border** = this stage raised a warning. Arrows are labelled with the data "
    "passed along."
)


def render_workflow(workflow, expanded: bool = False) -> None:
    """Data-path diagram plus one card per stage, all generated by the simulator itself."""
    st.graphviz_chart(workflow.to_dot(), width="content")
    st.caption(KIND_LEGEND)
    st.markdown(
        "Every box below was written by the code that ran it, with the values it "
        "actually used. When a model or design choice changes in the simulator, this "
        "description changes with it."
    )
    for i, s in enumerate(workflow.stages, 1):
        flag = "⚠️ " if s.warnings else ""
        with st.expander(f"**{i}. {flag}{s.title}**: {s.model}", expanded=expanded):
            st.markdown(s.what)
            c1, c2 = st.columns(2)
            if s.params:
                c1.markdown("**Settings used**")
                c1.table({"setting": list(s.params), "value": list(s.params.values())})
            if s.stats:
                c2.markdown("**What happened in this run**")
                c2.table({"result": list(s.stats), "value": list(s.stats.values())})
            if s.assumptions:
                st.markdown("**Assumes:** " + "; ".join(s.assumptions) + ".")
            for w in s.warnings:
                st.warning(w, icon="⚠️")
            if s.code:
                st.caption(f"Implemented in `{s.code}`")


EDITOR_URL = "http://127.0.0.1:8000"


def open_in_simulator(preset: str, label: str, key: str) -> None:
    """Link to the scene editor (``uv run grinray serve``) with this preset loaded."""
    st.link_button(label.replace("the Simulator", "the scene editor"),
                   f"{EDITOR_URL}/?preset={preset}", icon="🧪")  # fmt: skip
