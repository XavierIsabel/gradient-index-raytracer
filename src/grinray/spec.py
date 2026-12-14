"""Declarative simulation specs: a whole experiment as a JSON-serialisable description.

A ``SimulationSpec`` holds everything needed to reproduce a run: the ambient
medium, the components (boxes of matter whose index follows from species
densities via Lorentz-Lorenz, or is given directly), the light source, the
sensor, checkpoint planes, the wavelength lines and numerical settings. ``build``
turns it into simulator objects at one line and ``run`` traces it. Specs are what the
editor edits, saves and loads, and what ``grinray run spec.json`` executes. Only version 3
is read.

Expressions may use x, y, z (m, from the box centre), lam (vacuum wavelength, m),
T (K) and p (Pa). Every K and every direct n states the λ and T it is valid for.
Lengths in metres, angles in radians, densities in kg/m³, K in m³/kg.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import time
import typing
import warnings
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import numpy as np

from grinray.component import Component, ExpressionScalar, SampledScalar, Species
from grinray.detector import Detector
from grinray.expr import (
    ExpressionError,
    compile_expression,
    compile_state,
    compile_transmission,
    free_names,
)
from grinray.imaging import Imaging, Segments, Stop, analyze, segment_planes, segments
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
from grinray.scene import OverlapError, Scene, ValidityWarning, _check_overlap
from grinray.sources import background_plane, collimated_beam, point_source, random_dot_pattern
from grinray.state import ConstantScalar, StateScalar
from grinray.tracer import TraceOptions, TraceResult, trace
from grinray.workflow import Stage, fmt

SPEC_VERSION = 3
COMPONENT_MODES = ("species", "index")
SOURCE_KINDS = ("collimated", "point", "background")


class SpecError(ValueError):
    """One or more inputs of a spec are invalid; ``errors`` = [(path, message)]."""

    def __init__(self, errors: list[tuple[str, str]]):
        self.errors = errors
        super().__init__("; ".join(f"{p}: {m}" if p else m for p, m in errors))


@dataclass
class RangeSpec:
    """A validity range of an expression: ``var`` (lam, T or p) in [min, max] (SI)."""

    var: str = "lam"
    min: float = 0.0
    max: float = 0.0


@dataclass
class LineSpec:
    """One wavelength line: vacuum wavelength (m) and weight (stored for spectra)."""

    lam: float = 550e-9
    weight: float = 1.0


@dataclass
class SpeciesSpec:
    """One species: density ρ (expression of x, y, z, T, p, or .npy) and its specific
    refraction K (expression of lam, T, p), each with validity ranges and a source."""

    label: str = "air"
    rho: str = "1.225"
    rho_file: str = ""
    rho_valid: list[RangeSpec] = field(default_factory=list)
    rho_source: str = ""
    K: str = ""
    K_valid: list[RangeSpec] = field(default_factory=list)
    K_source: str = ""
    K_assumes_rho: str = ""  # the ρ a catalogue K was paired with (solids, liquids)


@dataclass
class ComponentSpec:
    """A box of matter at temperature T and pressure p (expressions of x, y, z, or
    .npy). ``mode`` "species": n from Lorentz-Lorenz of the species; "index": n given
    directly by the expression ``n`` (of x, y, z, lam, T, p) or the file ``file``.
    For files, ``spacing`` (if set) fixes the node spacing and the box size follows
    from the array shape; otherwise the samples span ``size``."""

    name: str = "component"
    center: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    size: list[float] = field(default_factory=lambda: [0.02, 0.02, 0.02])
    ramp: float = 1e-3
    T: str = "293.15"
    T_file: str = ""
    p: str = "101325"
    p_file: str = ""
    mode: str = "species"
    species: list[SpeciesSpec] = field(default_factory=lambda: [SpeciesSpec()])
    n: str = "1.0"
    n_valid: list[RangeSpec] = field(default_factory=list)
    n_source: str = ""
    file: str = ""
    spacing: float | None = None
    under_test: bool = False  # part of the object measured; the reference trace leaves it out
    shape: str = "box"  # "box", "surfaces" (front z = f1(x, y), back z = f2(x, y)) or "region"
    front: str = ""  # surfaces: front surface z = f1(x, y)
    back: str = ""  # surfaces: back surface z = f2(x, y)
    region: str = ""  # region: inside where g(x, y, z) > 0
    surface: str = "smooth"  # "smooth" (n ramps over `ramp`) or "sharp" (Snell's law)
    # at-rest state of a component under test (only the fields that differ); None: the
    # reference trace leaves the component out
    reference: dict | None = None


@dataclass
class AmbientSpec:
    """The uniform medium outside all components: n directly, or species with constant
    densities, at constant T and p. Evaluated per line to a number n_amb(λ)."""

    T: str = "293.15"
    p: str = "101325"
    mode: str = "index"
    n: str = "1.0"
    n_valid: list[RangeSpec] = field(default_factory=lambda: [
        RangeSpec("lam", 1e-8, 1e-3), RangeSpec("T", 0.0, 1e4)])  # fmt: skip
    n_source: str = "vacuum"
    species: list[SpeciesSpec] = field(default_factory=list)


@dataclass
class SourceSpec:
    """Light source. Parameters used per ``kind``:

    - collimated: center, direction, width, height, n_u, n_v, aperture, spread, n_spread
    - point: center (the point), direction (cone axis), half_angle, n_angle
    - background: center, direction (plane normal), width, height, n_u, n_v (dots),
      dot_fraction, seed, cone_half_angle, n_cone, aim_point (None = along direction)
    """

    kind: str = "collimated"
    center: list[float] = field(default_factory=lambda: [0.0, 0.0, -0.01])
    direction: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])
    width: float = 0.01
    height: float = 0.01
    n_u: int = 15
    n_v: int = 15
    aperture: str = "rect"
    spread: float = 0.0
    n_spread: int = 5
    half_angle: float = 0.05
    n_angle: int = 11
    dot_fraction: float = 0.3
    seed: int = 1
    cone_half_angle: float = 0.02
    n_cone: int = 5
    aim_point: list[float] | None = None
    power: float = 1.0


@dataclass
class DetectorSpec:
    """The sensor plane."""

    center: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.05])
    normal: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])
    width: float = 0.02
    height: float = 0.02
    pixels: list[int] = field(default_factory=lambda: [64, 64])


@dataclass
class StopSpec:
    """A thin plate at z = center[2] multiplying each crossing ray's power by
    clip(T(x, y), 0, 1); x, y in metres from the centre. ``step(u)`` is allowed."""

    name: str = "stop"
    center: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.03])
    transmission: str = "step(0.005**2 - x**2 - y**2)"


@dataclass
class OptionsSpec:
    """Numerical and validity-check settings (``TraceOptions`` without the wavelength,
    which comes from each line)."""

    opl_tol: float | None = None
    position_tol: float | None = None
    momentum_tol: float = 1e-9
    path_scale: float | None = None
    h_max: float | None = None
    eta_max: float = 0.01
    diffraction_phase_min: float = 0.1
    caustic_tol: float = 0.01
    noise_max: float = 0.1
    max_iterations: int = 200_000

    def trace_options(self, lam: float) -> TraceOptions:
        return TraceOptions(wavelength=lam, **dataclasses.asdict(self))


@dataclass
class SimulationSpec:
    name: str = "untitled"
    description: str = ""
    ambient: AmbientSpec = field(default_factory=AmbientSpec)
    components: list[ComponentSpec] = field(default_factory=list)
    source: SourceSpec = field(default_factory=SourceSpec)
    detector: DetectorSpec = field(default_factory=DetectorSpec)
    stops: list[StopSpec] = field(default_factory=list)
    checkpoints: list[float] = field(default_factory=list)
    wavelengths: list[LineSpec] = field(default_factory=lambda: [LineSpec()])
    options: OptionsSpec = field(default_factory=OptionsSpec)
    version: int = SPEC_VERSION

    # --- serialisation ---------------------------------------------------------
    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> SimulationSpec:
        version = data.get("version") if isinstance(data, dict) else None
        if version != SPEC_VERSION:
            message = (f"spec version {version} is not supported; this simulator reads "
                       f"version {SPEC_VERSION}")  # fmt: skip
            raise SpecError([("version", message)])
        return _from_dict(cls, data)

    @classmethod
    def from_json(cls, text: str) -> SimulationSpec:
        return cls.from_dict(json.loads(text))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())
        return path

    @classmethod
    def load(cls, path: str | Path) -> SimulationSpec:
        return cls.from_json(Path(path).read_text())

    def copy(self) -> SimulationSpec:
        return self.from_dict(self.to_dict())


def _from_dict(cls, data, path=""):
    """Nested dataclass from a dict. Unknown keys are errors (old formats are not read);
    missing keys take their defaults."""
    if not isinstance(data, dict):
        raise SpecError([(path, f"expected an object, got {type(data).__name__}")])
    fields = [f.name for f in dataclasses.fields(cls)]
    unknown = [k for k in data if k not in fields]
    if unknown:
        raise SpecError([(f"{path}.{k}".lstrip("."), f"unknown field {k!r}") for k in unknown])
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for name in fields:
        if name not in data:
            continue
        value, hint, at = data[name], hints[name], f"{path}.{name}".lstrip(".")
        if dataclasses.is_dataclass(hint):
            value = _from_dict(hint, value, at)
        elif typing.get_origin(hint) is list:
            (item,) = typing.get_args(hint)
            if dataclasses.is_dataclass(item):
                if not isinstance(value, list):
                    raise SpecError([(at, f"expected a list, got {type(value).__name__}")])
                value = [_from_dict(item, v, f"{at}[{i}]") for i, v in enumerate(value)]
        kwargs[name] = value
    return cls(**kwargs)


_REFERENCE_FORBIDDEN = ("name", "under_test", "reference")


def at_rest(cs: ComponentSpec, at: str) -> ComponentSpec:
    """The at-rest component: ``cs`` with the fields of ``cs.reference`` replacing its own
    (per field; a given species list replaces the whole list). Errors carry paths under
    ``at`` (e.g. ``components[1].reference.T``)."""
    loaded = dataclasses.asdict(cs)
    for key in ("under_test", "reference"):
        loaded.pop(key)
    return _from_dict(ComponentSpec, {**loaded, **copy.deepcopy(cs.reference or {})}, at)


def _reference_errors(cs: ComponentSpec, i: int):
    """(at-rest spec or None, structural errors of ``components[i].reference``)."""
    at = f"components[{i}].reference"
    if cs.reference is None:
        return None, []
    if not cs.under_test:
        return None, [(at, "only components under test have an at-rest state")]
    if not isinstance(cs.reference, dict):
        return None, [(at, f"expected an object, got {type(cs.reference).__name__}")]
    bad = [(f"{at}.{k}", f"{k!r} cannot be set at rest") for k in cs.reference
           if k in _REFERENCE_FORBIDDEN]  # fmt: skip
    if bad:
        return None, bad
    try:
        return at_rest(cs, at), []
    except SpecError as e:
        return None, e.errors


# --- validation -----------------------------------------------------------------------

_ALLOWED_VARS = {
    "K": {"lam", "T", "p"}, "rho": {"x", "y", "z", "T", "p"}, "T": {"x", "y", "z"},
    "p": {"x", "y", "z"}, "n": {"x", "y", "z", "lam", "T", "p"},
}  # fmt: skip
_POSITION = {"x", "y", "z"}


def _check_expr(errors, path, text, kind, uniform=False):
    """Parse ``text`` and report symbols ``kind`` may not use (x, y, z anywhere in the
    uniform ambient)."""
    try:
        used = free_names(text)
    except ExpressionError as e:
        errors.append((path, str(e)))
        return
    if uniform and used & _POSITION:
        bad = ", ".join(sorted(used & _POSITION))
        errors.append((path, f"uses {bad}: the ambient must be uniform"))
        return
    bad = sorted(used - _ALLOWED_VARS[kind])
    if bad:
        allowed = ", ".join(sorted(_ALLOWED_VARS[kind]))
        errors.append((path, f"uses {', '.join(bad)}: {kind} may use only {allowed}"))


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)


def _check_conditions(errors, path, ranges):
    have = {r.var for r in ranges}
    missing = [v for v in ("lam", "T") if v not in have]
    if missing:
        message = (f"state the conditions: add a range for {' and '.join(missing)} "
                   "(the wavelength and temperature this value is valid for)")  # fmt: skip
        errors.append((path, message))
    for i, r in enumerate(ranges):
        if r.var not in ("lam", "T", "p"):
            errors.append((f"{path}[{i}].var", f"unknown variable {r.var!r} (lam, T or p)"))
        bad = [k for k in ("min", "max") if not _is_number(getattr(r, k))]
        for k in bad:
            errors.append((f"{path}[{i}].{k}", "must be a number"))
        if not bad and not r.min <= r.max:
            errors.append((f"{path}[{i}].min", "min must not exceed max"))


def validate(spec: SimulationSpec) -> list[tuple[str, str]]:
    """Every error of the spec's lines, fields, expressions and stated conditions."""
    errors: list[tuple[str, str]] = []
    if not spec.wavelengths:
        errors.append(("wavelengths", "add at least one wavelength line"))
    for i, line in enumerate(spec.wavelengths):
        if not _is_number(line.lam):
            errors.append((f"wavelengths[{i}].lam", "must be a number: the wavelength in metres"))
        elif not 1e-8 < line.lam < 1e-3:
            errors.append((f"wavelengths[{i}].lam", "wavelength in metres (e.g. 550e-9)"))
        if not _is_number(line.weight):
            errors.append((f"wavelengths[{i}].weight", "must be a number"))
        elif line.weight < 0:
            errors.append((f"wavelengths[{i}].weight", "weight must be ≥ 0"))
    owners = [("ambient", spec.ambient, True)]
    owners += [(f"components[{i}]", c, False) for i, c in enumerate(spec.components)]
    for at, owner, uniform in owners:
        errors.extend(_owner_errors(at, owner, uniform))
    for i, cs in enumerate(spec.components):
        rest, errs = _reference_errors(cs, i)
        errors.extend(errs)
        if rest is not None:
            # every at-rest error except those already reported on the loaded field
            at = f"components[{i}].reference"
            loaded = set(_owner_errors(f"components[{i}]", cs, False))
            errors.extend(e for e in _owner_errors(at, rest, False)
                          if (e[0].replace(".reference", "", 1), e[1]) not in loaded)  # fmt: skip
    return errors


def _owner_errors(at: str, owner, uniform: bool) -> list[tuple[str, str]]:
    """Errors of the ambient's or a component's mode, T, p, n and species fields."""
    errors: list[tuple[str, str]] = []
    if owner.mode not in COMPONENT_MODES:
        errors.append((f"{at}.mode", f"unknown mode {owner.mode!r} (species or index)"))
        return errors
    for key in ("T", "p"):
        if not getattr(owner, f"{key}_file", ""):
            _check_expr(errors, f"{at}.{key}", getattr(owner, key), key, uniform)
    if owner.mode == "index":
        if not getattr(owner, "file", ""):
            _check_expr(errors, f"{at}.n", owner.n, "n", uniform)
        _check_conditions(errors, f"{at}.n_valid", owner.n_valid)
        return errors
    if not owner.species:
        errors.append((f"{at}.species", "add at least one species"))
    for j, sp in enumerate(owner.species):
        path = f"{at}.species[{j}]"
        if not sp.rho_file:
            _check_expr(errors, f"{path}.rho", sp.rho, "rho", uniform)
        _check_expr(errors, f"{path}.K", sp.K, "K")
        _check_conditions(errors, f"{path}.K_valid", sp.K_valid)
    return errors


# --- presets ------------------------------------------------------------------------


def preset_names() -> list[str]:
    folder = resources.files("grinray") / "presets"
    return sorted(
        p.name.removesuffix(".json") for p in folder.iterdir() if p.name.endswith(".json")
    )


def load_preset(name: str) -> SimulationSpec:
    text = (resources.files("grinray") / "presets" / f"{name}.json").read_text()
    return SimulationSpec.from_json(text)


# --- building -------------------------------------------------------------------------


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
    return np.broadcast_to(np.asarray(v, dtype=float), (3,)).copy()


def _load_npy(path_text: str, base_dir: Path) -> np.ndarray:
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


def build_source(ss: SourceSpec) -> RayBundle:
    if ss.kind == "collimated":
        return collimated_beam(
            ss.center, ss.direction, ss.width, ss.height, ss.n_u, ss.n_v, ss.power,
            aperture=ss.aperture, spread=ss.spread, n_spread=ss.n_spread,
        )  # fmt: skip
    if ss.kind == "point":
        return point_source(ss.center, ss.direction, ss.half_angle, ss.n_angle, ss.power)
    if ss.kind == "background":
        pattern = random_dot_pattern(ss.n_u, ss.n_v, ss.dot_fraction, seed=ss.seed)
        d = _vec3(ss.direction)
        up = (1, 0, 0) if abs(d[0]) < 0.9 * np.linalg.norm(d) else (0, 1, 0)
        return background_plane(
            ss.center, ss.direction, ss.width, ss.height, pattern, ss.cone_half_angle,
            ss.n_cone, aim_point=ss.aim_point, up=up, power=ss.power,
        )  # fmt: skip
    raise ValueError(f"unknown source kind {ss.kind!r} (expected one of {SOURCE_KINDS})")


def build_detector(ds: DetectorSpec) -> Detector:
    pixels = (int(ds.pixels[0]), int(ds.pixels[1]))
    n = _vec3(ds.normal)
    u_axis = (1, 0, 0) if abs(n[0]) < 0.9 * np.linalg.norm(n) else (0, 1, 0)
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
                _check_overlap(ref, item)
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


# --- running ------------------------------------------------------------------------------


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
            params=params, code="grinray.spec._reference_scene"))  # fmt: skip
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
