"""FastAPI app for the scene editor.

Routes (all JSON): presets, saved simulations, the materials catalogue (fills for a
species), disperses-like (a dispersion term for a direct n), preview (side slice + coarse
volume of n − n_amb at one wavelength line), slice (side or x–y, at the pixel centres of
a window, at one line), run (every line).
Invalid specs give HTTP 422 with ``{"errors": [{"path", "message"}]}``; the paths point
into the spec (``components[1].species[0].rho``) so the editor can mark the input. The
built frontend (``web/`` → ``static/``) is served at ``/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from grinray.build import build
from grinray.eos import EOS
from grinray.materials import CATALOGUE, disperses_like
from grinray.runner import run
from grinray.scene import ComponentError
from grinray.server.preview import (
    PLANES,
    QUANTITIES,
    encode,
    extent,
    pixel_slice,
    reference,
    side_slice,
    volume,
    xy_slice,
)
from grinray.spec import SimulationSpec, SpecError, load_preset, preset_names
from grinray.store import save_run, slug
from grinray.tubes import ray_families, tube_corners, tube_power

STATIC = Path(__file__).parent / "static"
N_DISPLAY_PLANES = 80
MAX_PATHS = 400


def find_root(start: Path | None = None) -> Path:
    """Nearest ancestor of ``start`` (default: cwd) holding a pyproject.toml, else start."""
    start = (start or Path.cwd()).resolve()
    for d in (start, *start.parents):
        if (d / "pyproject.toml").exists():
            return d
    return start


class _Invalid(Exception):
    def __init__(self, errors):
        self.errors = errors


def _parse(data) -> SimulationSpec:
    try:
        return SimulationSpec.from_dict(data)
    except SpecError as e:
        raise _Invalid(e.errors) from None
    except (TypeError, ValueError, KeyError, AttributeError) as e:
        raise _Invalid([("", f"not a valid simulation spec: {e}")]) from None


def _build(spec: SimulationSpec, root: Path, line: int = 0):
    try:
        return build(spec, base_dir=root, line=int(line))
    except SpecError as e:
        raise _Invalid(e.errors) from None
    except ValueError as e:
        raise _Invalid([("", str(e))]) from None


def _quantity(body) -> str:
    q = body.get("quantity", "n")
    if q not in QUANTITIES:
        raise HTTPException(422, "quantity must be n, T or p")
    return q


def _trace_payload(res, seg, rays) -> dict:
    """Per-ray data the editor needs to apply stops and bin images itself."""
    m = len(res.status)
    uv = np.full((m, 2), np.nan)
    if res.hits is not None:
        uv[res.hits.ray_index] = res.hits.uv
    return {
        "launch": encode(seg.launch), "states": encode(seg.states), "final": encode(seg.final),
        "final_dir": encode(seg.final_dir), "uv": encode(uv), "power": encode(rays.weights),
        "status": encode(res.status.astype(np.float32)),
        "tubes": _tubes_payload(rays),
    }  # fmt: skip


def _tubes_payload(rays) -> dict | None:
    """Tube corners (ray ids, exact in float32 below 2**24) and launch power per tube."""
    corners = tube_corners(rays)
    if not len(corners):
        return None
    power = tube_power(rays.weights, corners, ray_families(rays))
    return {"corners": encode(corners), "power": encode(power)}


def _paths(built, res) -> list[dict]:
    """At most MAX_PATHS drawn ray paths (launch, display planes, end), sorted along z."""
    m = len(res.status)
    pick = np.linspace(0, m - 1, min(m, MAX_PATHS)).round().astype(int)
    paths = []
    for i in np.unique(pick):
        pts = [built.rays.origins[i], *res.display_positions[:, i], res.positions[i]]
        pts = np.array([p for p in pts if np.all(np.isfinite(p))])
        order = np.argsort(pts[1:-1, 2]) + 1 if len(pts) > 2 else []
        pts = np.vstack([pts[:1], pts[order], pts[-1:]]) if len(pts) > 2 else pts
        paths.append({"points": pts.astype(np.float32).tolist(), "status": int(res.status[i]),
                      "ray": int(i)})  # fmt: skip
    return paths


def _line_payload(ln) -> dict:
    """Everything the editor shows for one wavelength line of a run."""
    built, res = ln.built, ln.result
    report = res.report
    problems = report.problems + ln.imaging.problems
    det = built.detector
    return {
        "lam": ln.lam, "weight": ln.weight, "paths": _paths(built, res),
        "counts": report.status_counts, "problems": problems, "trace_problems": report.problems,
        "verdict": "; ".join(problems) or "all checks passed", "warnings": ln.warnings,
        "object": _trace_payload(res, ln.segments, built.rays),
        "reference": None if ln.reference is None
        else _trace_payload(ln.reference, ln.reference_segments, built.rays),
        "sensor": {"center": det.center.tolist(), "u": det.u.tolist(), "v": det.v.tolist(),
                   "width": det.width, "height": det.height, "pixels": list(det.pixels)},
    }  # fmt: skip


def create_app(root: Path) -> FastAPI:
    root = Path(root)
    sims = root / "simulations"
    app = FastAPI(title="n scene editor")

    @app.exception_handler(ComponentError)
    def component_error(_request, exc: ComponentError):
        errors = [{"path": f"components[{exc.index}]", "message": str(exc)}]
        return JSONResponse({"errors": errors}, status_code=422)

    @app.exception_handler(_Invalid)
    def invalid(_request, exc: _Invalid):
        errors = [{"path": p, "message": m} for p, m in exc.errors]
        return JSONResponse({"errors": errors}, status_code=422)

    @app.get("/api/presets")
    def presets():
        out = []
        for key in preset_names():
            s = load_preset(key)
            out.append({"key": key, "name": s.name, "description": s.description})
        return out

    @app.get("/api/presets/{key}")
    def preset(key: str):
        if key not in preset_names():
            raise HTTPException(404, f"no preset {key!r}")
        return load_preset(key).to_dict()

    @app.get("/api/specs")
    def specs():
        files = sorted(sims.glob("*.json")) if sims.is_dir() else []
        out = []
        for f in files:
            try:
                title = SimulationSpec.load(f).name
            except (ValueError, TypeError, KeyError):  # SpecError is a ValueError
                title = f"{f.stem} (unreadable)"
            out.append({"name": f.stem, "title": title})
        return out

    @app.get("/api/specs/{name}")
    def load_spec(name: str):
        path = sims / f"{slug(name)}.json"
        if not path.exists():
            raise HTTPException(404, f"no simulation {name!r}")
        try:
            return SimulationSpec.load(path).to_dict()
        except SpecError as e:
            raise _Invalid(e.errors) from None

    @app.put("/api/specs/{name}")
    def save_spec(
        name: str, data: Annotated[dict, Body()], overwrite: Annotated[bool, Query()] = False
    ):
        spec = _parse(data)
        path = sims / f"{slug(name)}.json"
        if path.exists() and not overwrite:
            raise HTTPException(409, f"{path.name} already exists")
        spec.save(path)
        return {"path": str(path.relative_to(root))}

    @app.get("/api/materials")
    def materials():
        return [{"key": e.key, "name": e.name, "group": e.group, "source": e.source,
                 "fill": e.fill()} for e in CATALOGUE.values()]  # fmt: skip

    @app.post("/api/disperses-like")
    def disperses(body: Annotated[dict, Body()]):
        if body.get("key") not in CATALOGUE:
            raise HTTPException(404, f"no material {body.get('key')!r}")
        return disperses_like(body["key"], float(body["lam_ref"]), float(body["T_ref"]))

    @app.get("/api/eos")
    def eos():
        return [{"key": e.key, "name": e.name, "group": e.group, "source": e.source,
                 "fill": e.fill()} for e in EOS.values()]  # fmt: skip

    @app.post("/api/preview")
    def preview(body: Annotated[dict, Body()]):
        q = _quantity(body)
        built = _build(_parse(body.get("spec")), root, body.get("line", 0))
        lo, hi = extent(built)
        y_cut = float(body.get("y_cut", 0.0))
        scene = built.scene
        return {
            "n_ambient": scene.n_ambient, "quantity": q, "reference": reference(scene, q),
            "lo": lo.tolist(), "hi": hi.tolist(), "y_cut": y_cut,
            "side": encode(side_slice(scene, lo, hi, y_cut, quantity=q)),
            "volume": encode(volume(scene, lo, hi, quantity=q)), "warnings": built.warnings,
            "field_warnings": [{"path": a, "message": b} for a, b in built.field_warnings],
            "boxes": [{"center": c.center.tolist(), "size": c.size.tolist()}
                      for c in scene.components],
        }  # fmt: skip

    @app.post("/api/slice")
    def slice_(body: Annotated[dict, Body()]):
        q = _quantity(body)
        built = _build(_parse(body.get("spec")), root, body.get("line", 0))
        lo, hi = extent(built)
        window = body.get("window")
        if window is None:  # coarse x–y slice over the whole extent (node positions)
            z = float(body["z"])
            return {"z": z, "quantity": q, "reference": reference(built.scene, q), "lo": lo.tolist(), "hi": hi.tolist(),
                    "slice": encode(xy_slice(built.scene, lo, hi, z, quantity=q))}  # fmt: skip
        plane = body.get("plane", "xy")
        if plane not in PLANES or len(window) != 4:
            raise HTTPException(422, "plane must be 'xz' or 'xy' and window [h0, h1, v0, v1]")
        cut = float(body.get("cut", body.get("z", 0.0)))
        img = pixel_slice(
            built.scene, plane, cut, window, body.get("nx", 256), body.get("ny", 256), q
        )
        return {"plane": plane, "cut": cut, "quantity": q, "reference": reference(built.scene, q), "window": [float(w) for w in window],
                "lo": lo.tolist(), "hi": hi.tolist(), "slice": encode(img)}  # fmt: skip

    @app.post("/api/run")
    def run_(body: Annotated[dict, Body()]):
        spec = _parse(body.get("spec"))
        built = _build(spec, root)  # validates with paths before tracing
        z0 = float(built.rays.origins[:, 2].min())
        z1 = float(built.detector.center[2])
        planes = np.linspace(z0, z1, N_DISPLAY_PLANES + 2)[1:-1].tolist()
        r = run(spec, base_dir=root, display_planes=planes)
        folder = save_run(r, root / "runs")
        return {
            "lines": [_line_payload(ln) for ln in r.lines], "runtime": r.runtime,
            "folder": str(folder.relative_to(root)), "planes_z": r.first.segments.planes_z.tolist(),
            "n_rays": len(r.first.built.rays),
        }  # fmt: skip

    if STATIC.is_dir():
        app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app
