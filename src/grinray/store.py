"""Saving and loading runs.

A saved run is a folder:

    runs/<simulation name>/<timestamp>/
        spec.json       the exact spec that was run (reload it to rerun)
        lines.json      the wavelength lines, [{"lam", "weight"}], in run order
        summary.json    when, how long, ray counts, verdict per line
        report.json     the validity reports, one per line (``ValidityReport.to_dict``)
        workflow.json   the self-descriptions, one per line (``Workflow.to_dict``)
        data.npz        rays and results. Launch state: one copy. Per-ray results: a
                        leading line axis (L, M, ...). Detector hits are ragged (each
                        line detects its own rays), so ``hit_*`` rows of all lines are
                        concatenated and ``hit_line`` says which line each row is
        image.npy       power per pixel with the stops applied, shape (L, n_v, n_u)
        reference_image.npy, displacement.npz
                        only when components are under test: the reference images
                        (L, n_v, n_u) and, per ray detected in both traces, its sensor
                        shift and deflection (rows tagged by ``line``)
"""

from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from grinray.runner import Run
from grinray.spec import SimulationSpec
from grinray.workflow import Workflow

DEFAULT_SIM_DIR = Path("simulations")
DEFAULT_RUN_DIR = Path("runs")


def slug(name: str) -> str:
    """File-system-friendly version of a simulation name."""
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("_")
    return s or "untitled"


def save_spec(spec: SimulationSpec, folder: str | Path = DEFAULT_SIM_DIR) -> Path:
    return spec.save(Path(folder) / f"{slug(spec.name)}.json")


def list_specs(folder: str | Path = DEFAULT_SIM_DIR) -> list[Path]:
    folder = Path(folder)
    return sorted(folder.glob("*.json")) if folder.is_dir() else []


def save_run(run: Run, root: str | Path = DEFAULT_RUN_DIR) -> Path:
    """Write a run to ``root/<name>/<timestamp>/`` and return that folder."""
    stamp = run.started.replace(":", "-")
    folder = Path(root) / slug(run.spec.name) / stamp
    k = 1
    while folder.exists():  # two runs in the same second
        folder = Path(root) / slug(run.spec.name) / f"{stamp}_{k}"
        k += 1
    folder.mkdir(parents=True)

    first = run.first
    rays, det = first.built.rays, first.built.detector
    reports = [ln.result.report.to_dict() for ln in run.lines]
    run.spec.save(folder / "spec.json")
    lines = [{"lam": ln.lam, "weight": ln.weight} for ln in run.lines]
    (folder / "lines.json").write_text(json.dumps(lines, indent=2))
    (folder / "report.json").write_text(json.dumps(reports, indent=2))
    workflows = [ln.result.workflow.to_dict() for ln in run.lines]
    (folder / "workflow.json").write_text(json.dumps(workflows, indent=2))
    summary = {
        "name": run.spec.name,
        "started": run.started,
        "runtime_s": run.runtime,
        "n_rays": len(rays),
        "reference": first.reference is not None,
        "lines": [_line_summary(ln, rep) for ln, rep in zip(run.lines, reports, strict=True)],
        "warnings": run.warnings,
        "detector": {
            "center": np.asarray(det.center).tolist(),
            "width": det.width,
            "height": det.height,
            "pixels": list(det.pixels),
            "placement": det.placement,
        },
        "display_planes": run.display_planes,
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    ims = [ln.imaging for ln in run.lines]
    np.save(folder / "image.npy", np.stack([im.image for im in ims]))
    if first.imaging.reference_image is not None:
        np.save(folder / "reference_image.npy", np.stack([im.reference_image for im in ims]))
        np.savez_compressed(
            folder / "displacement.npz",
            line=np.concatenate([np.full(len(im.displacement_rays), i) for i, im in enumerate(ims)]),
            ray_index=np.concatenate([im.displacement_rays for im in ims]),
            displacement=np.concatenate([im.displacement for im in ims]),
            deflection=np.concatenate([im.deflection for im in ims]),
        )  # fmt: skip
    res = [ln.result for ln in run.lines]
    hits = [r.hits for r in res]

    def per_line(name):
        return np.stack([getattr(r, name) for r in res])

    def per_hit(name):
        return np.concatenate([getattr(h, name) for h in hits])

    np.savez_compressed(
        folder / "data.npz",
        origins=rays.origins, launch_directions=rays.directions, weights=rays.weights,
        grid_index=rays.grid_index if rays.grid_index is not None else np.zeros((0, 0)),
        status=per_line("status"), positions=per_line("positions"),
        momenta=per_line("momenta"), opl=per_line("opl"), path_length=per_line("path_length"),
        n_steps=per_line("n_steps"), flags=per_line("flags"), max_eta=per_line("max_eta"),
        fresnel_ratio=per_line("fresnel_ratio"), max_rel_drift=per_line("max_rel_drift"),
        checkpoint_z=first.result.checkpoint_z,
        checkpoint_positions=per_line("checkpoint_positions"),
        hit_line=np.concatenate([np.full(len(h.opl), i) for i, h in enumerate(hits)]),
        hit_positions=per_hit("positions"), hit_directions=per_hit("directions"),
        hit_opl=per_hit("opl"), hit_weights=per_hit("weights"), hit_uv=per_hit("uv"),
        hit_ray_index=per_hit("ray_index"), hit_on_sensor=per_hit("on_sensor"),
        hit_flags=per_hit("flags"),
    )  # fmt: skip
    return folder


def _line_summary(ln, rep: dict) -> dict:
    return {
        "lam": ln.lam,
        "weight": ln.weight,
        "status_counts": rep["status_counts"],
        "verdict": "; ".join(rep["problems"] + ln.imaging.problems) or "all checks passed",
        "blocked": ln.imaging.blocked,
        "stops": [c.text for c in ln.imaging.checks],
        "image_model": ln.imaging.image_model,
        "tubes": dataclasses.asdict(ln.imaging.tube_stats) if ln.imaging.tube_stats else None,
    }


@dataclass
class SavedRun:
    """A run loaded back from disk."""

    folder: Path
    spec: SimulationSpec
    lines: list[dict]  # [{"lam", "weight"}]
    summary: dict
    report: list[dict]  # one per line
    workflow: list[Workflow]  # one per line
    data: dict[str, np.ndarray]
    image: np.ndarray  # (L, n_v, n_u)

    @property
    def label(self) -> str:
        return f"{self.summary['name']} · {self.summary['started']}"


def load_run(folder: str | Path) -> SavedRun:
    folder = Path(folder)
    with np.load(folder / "data.npz") as npz:
        data = {k: npz[k] for k in npz.files}
    return SavedRun(
        folder=folder,
        spec=SimulationSpec.load(folder / "spec.json"),
        lines=json.loads((folder / "lines.json").read_text()),
        summary=json.loads((folder / "summary.json").read_text()),
        report=json.loads((folder / "report.json").read_text()),
        workflow=[
            Workflow.from_dict(w) for w in json.loads((folder / "workflow.json").read_text())
        ],
        data=data,
        image=np.load(folder / "image.npy"),
    )


def list_runs(root: str | Path = DEFAULT_RUN_DIR, name: str | None = None) -> list[Path]:
    """Run folders, newest first (optionally only those of one simulation)."""
    root = Path(root)
    if not root.is_dir():
        return []
    sims = [root / slug(name)] if name else [p for p in root.iterdir() if p.is_dir()]
    folders = [f for s in sims if s.is_dir() for f in s.iterdir() if (f / "summary.json").exists()]
    return sorted(folders, key=lambda f: f.name, reverse=True)
