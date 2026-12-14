"""The self-description attached to every trace (``result.workflow``)."""

import numpy as np

from grinray import Component, Detector, TraceOptions, collimated_beam, trace
from tests.scenes import box_grid, gaussian_bump, scene_with, test_lens


def _run(opts=None):
    lens = test_lens()
    bump = gaussian_bump((0, 0, -0.03), 3e-3, 2e-3, 0.01, 0.5e-3)
    scene = scene_with(1.0, bump, lens.component())
    beam = collimated_beam((0, 0, -0.045), (0, 0, 1), 6e-3, n_u=5)
    det = Detector.at_image_of(lens, -1e3, 0.02, 0.02, (8, 8))
    return trace(scene, beam, det, opts or TraceOptions(noise_max=1.0), warn=False)


def test_workflow_lists_every_stage_in_data_order():
    wf = _run().workflow
    keys = [s.key for s in wf.stages]
    assert keys == [
        "component0.index", "component0.faces", "component1.index", "component1.faces",
        "scene", "source",
        "tracer", "events", "sensor", "image", "checks",
    ]  # fmt: skip
    edges = {(a, b) for a, b, _ in wf.edges}
    assert ("component0.faces", "scene") in edges and ("component1.faces", "scene") in edges
    assert ("scene", "tracer") in edges and ("source", "tracer") in edges
    assert ("sensor", "image") in edges
    dot = wf.to_dot()
    assert dot.startswith("digraph") and all(f'"{k}"' in dot for k in keys)


def test_stages_carry_the_values_actually_used():
    res = _run(TraceOptions(wavelength=633e-9, noise_max=1.0))
    wf = res.workflow
    assert "6.330e-07" in wf.stage("tracer").params["wavelength λ0"]
    assert "symbolic" in wf.stage("component1.index").params["evaluated by"]
    assert "paraxial image" in wf.stage("sensor").params["placement"]
    assert wf.stage("tracer").stats["rays"] == "36"  # 5 x 5 cells -> 6 x 6 corner rays
    # the face warning raised when the bump was added is attached to its stage
    assert wf.stage("component0.faces").warnings
    assert "Dormand" in wf.stage("tracer").model


def test_density_components_describe_lorentz_lorenz():
    _, lo, x = box_grid((-0.01,) * 3, (0.01,) * 3, 1e-3)
    field = Component.from_grid(np.full(x.shape[:3], 1.2), 1e-3, lo, 1.0, k=1.6e-4)
    stages = field.describe()
    assert "Lorentz-Lorenz" in stages[0].model
    assert "B-spline" in stages[0].params["evaluated by"]
    assert stages[-1].key == "faces"
