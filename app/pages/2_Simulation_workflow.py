import streamlit as st
from common import render_report, render_workflow, setup_page
from experiments import EXPERIMENTS

setup_page("Simulation workflow: the data path of an experiment")

st.markdown(
    """
Pick an experiment. The simulator runs it and then **describes itself**: every stage
that touched the data, in order, with the model or numerical method it used, the
exact settings, what happened in this run, and the assumptions it relied on.

Nothing here is written by the app. Each stage comes from a `describe()` method that
lives next to the code implementing it (`grinray.medium`, `grinray.lens`, `grinray.scene`, `grinray.sources`,
`grinray.detector`, `grinray.tracer`, `grinray.validity`), and `trace()` attaches the assembled
workflow to every result (`result.workflow`). When a model is swapped or a design
choice changes, this page changes with it.

**How to read it:** follow the arrows from the inputs at the top (density grid, lens,
light source) down through the scene and the ray tracer to the sensor and image at the
bottom. The validity checks watch the tracer and the image and deliver the verdict.
Expand any stage for its details.
"""
)

name = st.selectbox("Experiment", list(EXPERIMENTS))
if "Plume" in name:
    st.caption(
        "Plume runs use a reduced resolution here (16 × 16 background points) so they take "
        "about 20 s. The Plume walkthrough page lets you choose the resolution."
    )
scene, rays, result, warnings = EXPERIMENTS[name]()

st.subheader("Data path")
render_workflow(result.workflow)

st.subheader("Outcome")
render_report(result.report)

with st.expander("The same workflow as plain text (copy-pasteable)"):
    st.code(result.workflow.to_text(), language=None)
