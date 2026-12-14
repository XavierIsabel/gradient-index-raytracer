"""Running a spec: trace every wavelength line, with the reference trace and the imaging.

``run`` builds each line (``grinray.build``), traces it, traces the reference scene when
components are under test, and applies stops and the sensor-image checks
(``grinray.imaging``).
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from grinray.build import Built, build
from grinray.imaging import Imaging, Segments, analyze, segment_planes, segments
from grinray.scene import ValidityWarning
from grinray.spec import SimulationSpec
from grinray.tracer import TraceResult, trace
from grinray.workflow import Stage, fmt


@dataclass
class LineRun:
    """One wavelength line of a run."""

    lam: float
    weight: float
    built: Built
    result: TraceResult
    warnings: list[str]
    reference: TraceResult | None = None  # the same rays without the components under test
    segments: Segments | None = None
    reference_segments: Segments | None = None
    imaging: Imaging | None = None  # stops applied, images, comparison, stop checks


@dataclass
class Run:
    """A spec traced at every wavelength line."""

    spec: SimulationSpec
    lines: list[LineRun]
    started: str  # ISO timestamp
    runtime: float  # s, all lines
    display_planes: list[float] = field(default_factory=list)

    @property
    def first(self) -> LineRun:
        return self.lines[0]

    @property
    def warnings(self) -> list[str]:
        """All lines' warnings, prefixed with the line when there are several."""
        if len(self.lines) == 1:
            return list(self.lines[0].warnings)
        return [f"{ln.lam * 1e9:.1f} nm: {w}" for ln in self.lines for w in ln.warnings]


def _run_line(spec, base_dir, line, display_planes) -> LineRun:
    """Build and trace one wavelength line, its reference trace and its images."""
    built = build(spec, base_dir, line)
    planes = segment_planes(built.scene)
    shown = sorted(set(display_planes or []) | set(planes))
    args = (built.rays, built.detector, built.options, built.checkpoints)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ValidityWarning)
        result = trace(built.scene, *args, display_planes=shown)
    ref = rseg = None
    if built.reference_scene is not None:
        ref = trace(built.reference_scene, *args, display_planes=shown, warn=False)
        rseg = segments(ref, built.rays, planes)
    seg = segments(result, built.rays, planes)
    n_sensor = float(built.scene.evaluate(np.atleast_2d(built.detector.center))[0][0])
    imaging = analyze(built.stops, built.detector, (result, seg),
                      (ref, rseg) if ref is not None else None, built.lam, built.rays,
                      n_sensor=n_sensor)  # fmt: skip
    if built.reference_scene is not None:
        name = [cs.name for cs in spec.components]
        params = {
            name[i]: f"at-rest state ({', '.join(keys)})"
            if keys
            else "at-rest state (same as loaded)"
            for i, keys in built.reference_kept
        }
        params |= {name[i]: "left out" for i in built.reference_left_out}
        result.workflow.add(Stage(
            key="reference", title="Reference trace", kind="numerics",
            model="the same rays through the scene at rest",
            what=("The rays are traced a second time through the reference scene: components "
                  "not under test unchanged, components under test in their at-rest state or "
                  "left out. The sensor view compares the two traces."),
            params=params, code="grinray.build._reference_scene"))  # fmt: skip
    dl = imaging.diffraction
    if dl is not None:
        result.workflow.add(Stage(
            key="diffraction_limit", title="Diffraction limit at the sensor", kind="check",
            model="Airy radius r_A = 0.61 λ/(n sin θ) per family of rays from one source point",
            what=("For every family that converges onto the sensor, its rms spot is compared "
                  "with r_A, θ the half-angle of its directions; split families are compared "
                  "with their blur along the split. Detail finer than r_A is flagged (f)."),
            params={"λ": fmt(built.lam, "m"), "n at the sensor": f"{n_sensor:.6f}",
                    "imaging families": str(dl.n_imaging),
                    "median r_A": fmt(float(np.median(dl.r_airy)), "m") if dl.r_airy else "—",
                    "flagged": str(len(dl.below) + len(dl.splits))},
            assumptions=[("θ from ray directions: r_A is a scale, not a diffraction calculation "
                          "(no apodization, aberrated wavefronts or partial coherence)")],
            code="grinray.imaging.diffraction_limit"))  # fmt: skip
    # the reference trace's own checks (at-rest components are physics of their own)
    ref_problems = (
        []
        if ref is None
        else [
            f"reference trace: {m}" for m in ref.report.problems if m not in result.report.problems
        ]
    )
    return LineRun(
        lam=built.lam, weight=float(spec.wavelengths[line].weight), built=built, result=result,
        warnings=built.warnings + [str(w.message) for w in caught] + imaging.problems
        + ref_problems,
        reference=ref, segments=seg, reference_segments=rseg, imaging=imaging,
    )  # fmt: skip


def run(
    spec: SimulationSpec,
    base_dir: str | Path = ".",
    display_planes: list[float] | None = None,
) -> Run:
    """Build and trace a spec at every wavelength line.

    ``display_planes`` are extra z values where positions are recorded only to
    draw ray paths; they do not take part in the crossing check.

    When components are marked ``under_test`` the same rays are traced again through the
    reference scene (their at-rest state, or without them). Stops are applied afterwards (``grinray.imaging``).
    """
    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    t0 = time.perf_counter()
    lines = [_run_line(spec, base_dir, i, display_planes) for i in range(len(spec.wavelengths))]
    return Run(spec=spec, lines=lines, started=started, runtime=time.perf_counter() - t0,
               display_planes=list(display_planes or []))  # fmt: skip
