"""Building a spec: the scene, rays, sensor, options and stops of one wavelength line.

``build`` turns a ``SimulationSpec`` into simulator objects. Every field is checked as it
is built; all problems are collected and raised together as one ``SpecError`` whose
entries carry the spec path of the field (``components[1].species[0].rho``), which the
editor uses to point at it. Warnings about stated validity ranges, thin shapes and
thermal expansion are collected on the ``Built`` result.
"""

from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from grinray.component import Component, ExpressionScalar, SampledScalar, Species
from grinray.detector import Detector
from grinray.expr import (
    ExpressionError,
    compile_expression,
    compile_state,
    compile_transmission,
)
from grinray.imaging import Stop
from grinray.medium import ROOM_TEMPERATURE, STANDARD_PRESSURE, index_from_k_rho
from grinray.ranges import (
    FINE,
    GRID,
    box_range_warnings,
    expansion_warning,
    format_range,
    outside,
    pair_mismatch,
    state_span,
)
from grinray.rays import RayBundle
from grinray.scene import OverlapError, Scene, ValidityWarning, check_overlap
from grinray.sources import background_plane, collimated_beam, point_source, random_dot_pattern
from grinray.spec import (
    COMPONENT_MODES,
    SOURCE_KINDS,
    AmbientSpec,
    ComponentSpec,
    DetectorSpec,
    RangeSpec,
    SimulationSpec,
    SourceSpec,
    SpecError,
    at_rest,
    validate,
)
from grinray.state import ConstantScalar, StateScalar
from grinray.tracer import TraceOptions

NEAR_X_AXIS = 0.9  # |cos| of the angle above which a plane normal counts as along x


@dataclass
class Built:
    """Simulator objects made from a spec."""

    spec: SimulationSpec
    scene: Scene
    rays: RayBundle
    detector: Detector
    options: TraceOptions
    checkpoints: list[float]
    warnings: list[str]
    stops: list[Stop] = field(default_factory=list)
    reference_scene: Scene | None = None  # components not under test + at-rest states
    lam: float = 550e-9  # the line this scene was built at (vacuum wavelength, m)
    line: int = 0
    field_warnings: list[tuple[str, str]] = field(default_factory=list)  # (spec path, message)
    reference_kept: list[tuple[int, list[str]]] = field(default_factory=list)  # (i, keys)
    reference_left_out: list[int] = field(default_factory=list)


def _vec3(v) -> np.ndarray:
    """A float 3-vector from a scalar or a sequence of three."""
    return np.broadcast_to(np.asarray(v, dtype=float), (3,)).copy()


def _load_npy(path_text: str, base_dir: Path) -> np.ndarray:
    """A 3D array from a .npy file, relative paths taken from ``base_dir``."""
    path = Path(path_text)
    if not path.is_absolute():
        path = base_dir / path
    data = np.load(path)
    if data.ndim != 3:
        raise ValueError(f"{path}: expected a 3D array, got shape {data.shape}")
    return data


def _warn_if_thin(comp: Component, cs: ComponentSpec) -> None:
    """Sharp surfaces: steps near them may be as long as ramp/5, so a thinner shape can be
    stepped over without being seen. Sample the thickness back − front over the box."""
    t = np.linspace(-0.5, 0.5, 21)
    x, y = np.meshgrid(t * comp.size[0], t * comp.size[1])
    u = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    with np.errstate(all="ignore"):
        f = compile_expression(cs.front).evaluate(u)[0]
        b = compile_expression(cs.back).evaluate(u)[0]
    thick = b - f
    thick = thick[np.isfinite(thick) & (thick > 0)]
    if thick.size and thick.min() < comp.face_step:
        msg = (f"component '{comp.name}': the shape is thinner ({thick.min():.3g} m) than the "
               f"smallest step near sharp surfaces (ramp/5 = {comp.face_step:.3g} m): rays may "
               "step over it unseen; reduce the face ramp")  # fmt: skip
        warnings.warn(msg, ValidityWarning, stacklevel=2)
        comp.warnings.append(msg)


def _shape_surfaces(cs: ComponentSpec, at: str, errors: list) -> list[str]:
    """Extra bounding surfaces g_k > 0 for the component's shape (errors with paths)."""
    if cs.shape == "box":
        return []
    if cs.shape == "surfaces":
        pairs = [("front", cs.front, "z - ({})"), ("back", cs.back, "({}) - z")]
    elif cs.shape == "region":
        pairs = [("region", cs.region, "{}")]
    else:
        errors.append((f"{at}.shape", f"unknown shape {cs.shape!r} (box, surfaces or region)"))
        return []
    out = []
    for field_, text, form in pairs:
        try:
            compile_expression(text)
            out.append(form.format(text))
        except ExpressionError as e:
            errors.append((f"{at}.{field_}", str(e)))
    return out


def _state_fields(owner, base_dir: Path, size, errors: list, at: str):
    """T and p fields of a component (or the ambient) as scalars of position."""
    out = []
    for key, fallback in (("T", ROOM_TEMPERATURE), ("p", STANDARD_PRESSURE)):
        text, file = getattr(owner, key), getattr(owner, f"{key}_file", "")
        try:
            if file:
                out.append(SampledScalar(_load_npy(file, base_dir), size, source=file))
            else:
                c = compile_expression(text)
                out.append(ConstantScalar(c.constant_value()) if c.is_constant
                           else ExpressionScalar(text))  # fmt: skip
        except (ExpressionError, OSError, ValueError) as e:
            errors.append((f"{at}.{key}_file" if file else f"{at}.{key}", str(e)))
            out.append(ConstantScalar(fallback))
    return out


def _state_field(text: str, lam: float, Tf, pf, errors: list, path: str):
    try:
        return StateScalar(compile_state(text, lam), Tf, pf)
    except (ExpressionError, ValueError) as e:
        errors.append((path, str(e)))
    return None


def ambient_index(a: AmbientSpec, lam: float) -> float:
    """n of the uniform ambient at the vacuum wavelength ``lam``."""
    errors: list[tuple[str, str]] = []
    Tf, pf = _state_fields(a, Path("."), np.ones(3), errors, "ambient")
    origin = np.zeros((1, 3))

    def value(text, path):
        f = _state_field(text, lam, Tf, pf, errors, path)
        return 0.0 if f is None else float(f.evaluate(origin, False)[0][0])

    if a.mode == "index":
        n = value(a.n, "ambient.n")
    else:
        L = sum(value(sp.K, f"ambient.species[{j}].K") * value(sp.rho, f"ambient.species[{j}].rho")
                for j, sp in enumerate(a.species))  # fmt: skip
        n = float(index_from_k_rho(L)) if 0 <= L < 1 else float("nan")
    if not errors and not (np.isfinite(n) and n > 0):
        errors.append(("ambient", f"n of the ambient is not a positive number ({n:g})"))
    if errors:
        raise SpecError(errors)
    return n


def build_component(cs: ComponentSpec, i: int, n_amb: float, base_dir: Path,
                    lam: float = 550e-9, at: str | None = None) -> Component:  # fmt: skip
    """Component from its spec at the vacuum wavelength ``lam``; raises SpecError with
    paths into ``at`` (default ``components[i]``; the at-rest state uses
    ``components[i].reference``)."""
    at = at or f"components[{i}]"
    errors: list[tuple[str, str]] = []
    size = _vec3(cs.size)

    def sampled(file: str, file_path: str):
        nonlocal size
        try:
            data = _load_npy(file, base_dir)
            if cs.spacing:
                size = (np.array(data.shape) - 1) * float(cs.spacing)
            return SampledScalar(data, size, source=file)
        except (OSError, ValueError) as e:
            errors.append((file_path, str(e)))
        return None

    # files fix the box size first (with ``spacing``); T and p are then sampled over it
    files = {}
    if cs.mode == "index" and cs.file:
        files["n"] = sampled(cs.file, f"{at}.file")
    elif cs.mode == "species":
        for j, sp in enumerate(cs.species):
            if sp.rho_file:
                files[j] = sampled(sp.rho_file, f"{at}.species[{j}].rho_file")
    Tf, pf = _state_fields(cs, base_dir, size, errors, at)

    species = index = None
    if cs.mode == "species":
        species = []
        if not cs.species:
            errors.append((f"{at}.species", "add at least one species"))
        for j, sp in enumerate(cs.species):
            path = f"{at}.species[{j}]"
            density = files.get(j) if sp.rho_file else _state_field(
                sp.rho, lam, Tf, pf, errors, f"{path}.rho")  # fmt: skip
            k = _state_field(sp.K, lam, Tf, pf, errors, f"{path}.K")
            if density is not None and k is not None:
                species.append(Species(density, k, sp.label))
    elif cs.mode == "index":
        index = files.get("n") if cs.file else _state_field(cs.n, lam, Tf, pf, errors, f"{at}.n")
    else:
        errors.append((f"{at}.mode", f"unknown mode {cs.mode!r} (expected {COMPONENT_MODES})"))
    surfaces = _shape_surfaces(cs, at, errors)
    if cs.surface not in ("smooth", "sharp"):
        errors.append((f"{at}.surface", f"unknown surface {cs.surface!r} (smooth or sharp)"))
    if errors:
        raise SpecError(errors)
    try:
        comp = Component(_vec3(cs.center), size, cs.ramp, n_amb, species=species, index=index,
                         name=cs.name, surfaces=surfaces, sharp=cs.surface == "sharp")  # fmt: skip
        comp.state_fields = (Tf, pf)
        comp.box_state = state_span(comp)
        for var, unit in (("T", "K"), ("p", "Pa")):
            lo = comp.box_state.get(var, (1.0, 1.0))[0]
            if lo <= 0 and not (var == "p" and lo == 0):  # p = 0 is a vacuum
                cmp = ">= 0" if var == "p" else "> 0"
                msg = (f"{var} must be {cmp} {unit} everywhere in the box "
                       f"(min {lo:.4g} {unit} on a {GRID}³ grid over the matter)")  # fmt: skip
                raise SpecError([(f"{at}.{var}", msg)])
        if comp.sharp and cs.shape == "surfaces":
            _warn_if_thin(comp, cs)
        # evaluate once on a coarse grid so invalid values (n <= 0, K*rho >= 1) show here
        t = np.linspace(-0.5, 0.5, 5)
        grid = np.stack(np.meshgrid(t, t, t, indexing="ij"), -1).reshape(-1, 3) * comp.size
        comp.evaluate(comp.center + grid)
    except SpecError:
        raise
    except ValueError as e:
        raise SpecError([(at, str(e))]) from None
    comp.lam = lam
    items = []
    if cs.mode == "species":
        for j, sp in enumerate(cs.species):
            items.append((f"K of '{sp.label}'", sp.K_source, sp.K_valid,
                          f"{at}.species[{j}].K_valid"))  # fmt: skip
            if sp.rho_valid or sp.rho_source:
                items.append((f"ρ of '{sp.label}'", sp.rho_source, sp.rho_valid,
                              f"{at}.species[{j}].rho_valid"))  # fmt: skip
    else:
        items.append(("n", cs.n_source, cs.n_valid, f"{at}.n_valid"))
    comp.conditions = [(w, s, [dataclasses.asdict(r) for r in rs], path)
                       for w, s, rs, path in items]  # fmt: skip
    for msg in _lam_warnings(comp.conditions, lam, f"in component '{cs.name}'"):
        warnings.warn(msg, ValidityWarning, stacklevel=2)
        comp.warnings.append(msg)
    fw = box_range_warnings(comp)
    if not comp.box_state:
        fw.append((f"{at}.T", (
            f"component '{cs.name}': the box-wide T/p check could not sample the component: "
            f"no point of a {GRID}³ grid over the box (refined to {FINE} points along each "
            "axis) lies in its shape; T > 0, p ≥ 0 and the T/p ranges are checked only along "
            "the rays")))  # fmt: skip
    if cs.mode == "species":
        for j, sp in enumerate(cs.species):
            if sp.rho_file:
                continue
            if pair_mismatch(sp.K_assumes_rho, sp.rho):
                msg = (f"K of '{sp.label}' in component '{cs.name}' was paired with "
                       f"ρ = {sp.K_assumes_rho}; with ρ = {sp.rho}, n differs from the "
                       f"source's n(λ, T)")  # fmt: skip
                fw.append((f"{at}.species[{j}].rho", msg))
            if msg := expansion_warning(comp, sp.rho, sp.label):
                fw.append((f"{at}.T", msg))
    for _path, msg in fw:
        warnings.warn(msg, ValidityWarning, stacklevel=2)
        comp.warnings.append(msg)
    comp.field_warnings = fw
    return comp


def _lam_warnings(conditions, lam: float, where: str) -> list[str]:
    """One message per expression whose stated λ range excludes the line ``lam``."""
    out = []
    for what, source, ranges, _path in conditions:
        for r in outside([RangeSpec(**r) for r in ranges], "lam", lam, lam):
            out.append(f"line {lam * 1e9:.1f} nm: {what} {where} is valid for "
                       f"{r.min * 1e9:.4g}–{r.max * 1e9:.4g} nm ({source or 'no source'})")  # fmt: skip
    return out


def _ambient_conditions(a: AmbientSpec) -> list:
    """(what, source, ranges, spec path) of every formula of the ambient."""
    if a.mode == "index":
        items = [("n", a.n_source, a.n_valid, "ambient.n_valid")]
    else:
        items = []
        for j, sp in enumerate(a.species):
            items.append((f"K of '{sp.label}'", sp.K_source, sp.K_valid,
                          f"ambient.species[{j}].K_valid"))  # fmt: skip
            if sp.rho_valid or sp.rho_source:
                items.append((f"ρ of '{sp.label}'", sp.rho_source, sp.rho_valid,
                              f"ambient.species[{j}].rho_valid"))  # fmt: skip
    return [(w, s, [dataclasses.asdict(r) for r in rs], path) for w, s, rs, path in items]


def ambient_state(a: AmbientSpec) -> tuple[float, float]:
    """(T, p) of the uniform ambient, as ``ambient_index`` evaluates them (at the origin)."""
    Tf, pf = _state_fields(a, Path("."), np.ones(3), [], "ambient")
    origin = np.zeros((1, 3))
    return float(Tf.evaluate(origin, False)[0][0]), float(pf.evaluate(origin, False)[0][0])


def _ambient_range_warnings(a: AmbientSpec, T: float, p: float) -> list[tuple[str, str]]:
    """(spec path, message) for every stated T or p range the ambient state lies outside."""
    out = []
    for what, source, ranges, path in _ambient_conditions(a):
        for r in outside([RangeSpec(**r) for r in ranges], "T", T, T):
            out.append(
                (
                    path,
                    (
                        f"the ambient is at T {T:.6g} K; {what} is valid for "
                        f"{format_range('T', r.min, r.max)} ({source or 'no source'})"
                    ),
                )
            )
        for r in outside([RangeSpec(**r) for r in ranges], "p", p, p):
            out.append(
                (
                    path,
                    (
                        f"the ambient is at p {p:.3g} Pa; {what} is valid for "
                        f"{format_range('p', r.min, r.max)} ({source or 'no source'})"
                    ),
                )
            )
    return out


def _source_size_errors(ss: SourceSpec) -> list[tuple[str, str]]:
    """Several rows (or columns) of rays on a source of zero height (or width) would all
    start at the same place: identical rays stacked on top of each other."""
    if ss.kind == "point":
        return []
    out = []
    sides = ((ss.n_u, ss.width, "width", "x"), (ss.n_v, ss.height, "height", "y"))
    for count, size, name, axis in sides:
        if count > 1 and size <= 0:
            message = (
                f"{name} is 0: the {count} rays in {axis} would all start at the same {axis} "
                f"(identical copies). Set a {name} or use 1 ray in {axis}."
            )
            out.append((f"source.{name}", message))
    return out


def _in_plane_axis(normal) -> tuple[int, int, int]:
    """x as the in-plane u axis of a plane, or y when the normal lies close to x."""
    n = _vec3(normal)
    return (1, 0, 0) if abs(n[0]) < NEAR_X_AXIS * np.linalg.norm(n) else (0, 1, 0)


def build_source(ss: SourceSpec) -> RayBundle:
    """The ray bundle of a source spec."""
    if ss.kind == "collimated":
        return collimated_beam(
            ss.center, ss.direction, ss.width, ss.height, ss.n_u, ss.n_v, ss.power,
            aperture=ss.aperture, spread=ss.spread, n_spread=ss.n_spread,
        )  # fmt: skip
    if ss.kind == "point":
        return point_source(ss.center, ss.direction, ss.half_angle, ss.n_angle, ss.power)
    if ss.kind == "background":
        pattern = random_dot_pattern(ss.n_u, ss.n_v, ss.dot_fraction, seed=ss.seed)
        up = _in_plane_axis(ss.direction)
        return background_plane(
            ss.center, ss.direction, ss.width, ss.height, pattern, ss.cone_half_angle,
            ss.n_cone, aim_point=ss.aim_point, up=up, power=ss.power,
        )  # fmt: skip
    raise ValueError(f"unknown source kind {ss.kind!r} (expected one of {SOURCE_KINDS})")


def build_detector(ds: DetectorSpec) -> Detector:
    """The sensor of a detector spec."""
    pixels = (int(ds.pixels[0]), int(ds.pixels[1]))
    u_axis = _in_plane_axis(ds.normal)
    return Detector(ds.center, ds.normal, ds.width, ds.height, pixels, u_axis=u_axis,
                    placement="fixed position (from the spec)")  # fmt: skip


def build(spec: SimulationSpec, base_dir: str | Path = ".", line: int = 0) -> Built:
    """Turn a spec into scene, rays, detector and options at wavelength line ``line``.

    Raises ``SpecError`` listing every invalid input with its path."""
    base_dir = Path(base_dir)
    errors = validate(spec)
    if errors:
        raise SpecError(errors)
    if not 0 <= line < len(spec.wavelengths):
        message = f"no line {line} (the spec has {len(spec.wavelengths)})"
        raise SpecError([("wavelengths", message)])
    lam = float(spec.wavelengths[line].lam)
    n_amb = ambient_index(spec.ambient, lam)
    scene = Scene(n_amb)
    scene.T_ambient, scene.p_ambient = ambient_state(spec.ambient)
    field_warnings: list[tuple[str, str]] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ValidityWarning)
        for msg in _lam_warnings(_ambient_conditions(spec.ambient), lam, "of the ambient"):
            warnings.warn(msg, ValidityWarning, stacklevel=2)
        field_warnings += _ambient_range_warnings(spec.ambient, scene.T_ambient, scene.p_ambient)
        for _path, msg in field_warnings:
            warnings.warn(msg, ValidityWarning, stacklevel=2)
        for i, cs in enumerate(spec.components):
            try:
                comp = scene.add(build_component(cs, i, n_amb, base_dir, lam))
                field_warnings += comp.field_warnings
            except SpecError as e:
                errors.extend(e.errors)
            except OverlapError as e:  # mark both boxes, whichever one was moved
                errors.append((f"components[{i}]", str(e)))
                errors.append((f"components[{e.other}]", str(e)))
            except ValueError as e:
                errors.append((f"components[{i}]", str(e)))
    errors.extend(_source_size_errors(spec.source))
    try:
        rays = build_source(spec.source)
    except ValueError as e:
        errors.append(("source", str(e)))
    try:
        detector = build_detector(spec.detector)
    except ValueError as e:
        errors.append(("detector", str(e)))
    stops = _build_stops(spec, scene, errors)
    if errors:
        raise SpecError(errors)
    loaded_warnings = [str(w.message) for w in caught]
    reference, kept, left_out, rest_warnings = _reference_scene(
        spec, scene, n_amb, base_dir, lam, loaded_warnings, field_warnings)  # fmt: skip
    return Built(
        spec=spec, scene=scene, rays=rays, detector=detector,
        options=spec.options.trace_options(lam), checkpoints=sorted(spec.checkpoints),
        warnings=loaded_warnings + rest_warnings, stops=stops, reference_scene=reference,
        lam=lam, line=line, field_warnings=field_warnings, reference_kept=kept,
        reference_left_out=left_out,
    )  # fmt: skip


def _reference_scene(spec, scene, n_amb, base_dir, lam, loaded_warnings, field_warnings):
    """The scene of the reference trace: components not under test (shared with the loaded
    scene) and at-rest states; components under test without one are left out. Returns
    (scene or None, kept, left_out, plain at-rest warnings). At-rest field warnings are
    appended to ``field_warnings``; overlaps and at-rest build errors raise SpecError."""
    if not any(cs.under_test for cs in spec.components):
        return None, [], [], []
    ref = Scene(n_amb)
    ref.T_ambient, ref.p_ambient = scene.T_ambient, scene.p_ambient
    kept, left_out, owner, errors, plain = [], [], [], [], []
    loaded_fw = set(field_warnings)
    for i, (cs, comp) in enumerate(zip(spec.components, scene.components, strict=True)):
        at = f"components[{i}].reference"
        if not cs.under_test:
            item, path = comp, f"components[{i}]"
        elif cs.reference is None:
            left_out.append(i)
            continue
        else:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ValidityWarning)
                try:
                    item = build_component(at_rest(cs, at), i, n_amb, base_dir, lam, at=at)
                except SpecError as e:
                    errors.extend(e.errors)
                    continue
                except ValueError as e:
                    errors.append((at, str(e)))
                    continue
            plain += [f"at rest: {w.message}" for w in caught
                      if str(w.message) not in loaded_warnings]  # fmt: skip
            field_warnings.extend(fw for fw in item.field_warnings if fw not in loaded_fw)
            kept.append((i, sorted(cs.reference)))
            path = at
        try:
            if not cs.under_test:  # shared with the loaded scene: overlap check only
                check_overlap(ref, item)
                ref.components.append(item)
            else:  # an at-rest build: its face notes are new
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ValidityWarning)
                    ref.add(item)
                plain += [f"at rest: {w.message}" for w in caught
                          if str(w.message) not in loaded_warnings]  # fmt: skip
        except OverlapError as e:
            errors.append((path, str(e)))
            errors.append((owner[e.other], str(e)))
            continue
        owner.append(path)
    if errors:
        raise SpecError(errors)
    return ref, kept, left_out, list(dict.fromkeys(plain))


def _build_stops(spec: SimulationSpec, scene: Scene, errors: list) -> list[Stop]:
    """Stops of the spec; errors on their transmission or position go to ``errors``."""
    stops = []
    for i, ss in enumerate(spec.stops):
        try:
            t = compile_transmission(ss.transmission)
            t.evaluate(np.zeros(1), np.zeros(1))
        except ValueError as e:  # ExpressionError is a ValueError
            errors.append((f"stops[{i}].transmission", str(e)))
            continue
        z = float(_vec3(ss.center)[2])
        inside = [c for c in scene.components if c.lo[2] < z < c.hi[2]]
        if inside:
            c = inside[0]
            message = (
                f"stop '{ss.name}' at z = {z * 1e3:.3f} mm lies inside component '{c.name}' "
                f"({c.lo[2] * 1e3:.3f} … {c.hi[2] * 1e3:.3f} mm): stops must sit in the "
                "ambient medium"
            )
            errors.append((f"stops[{i}]", message))
            continue
        stops.append(Stop(ss.name, _vec3(ss.center), t))
    return stops
