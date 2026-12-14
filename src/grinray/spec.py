"""Declarative simulation specs: a whole experiment as a JSON-serialisable description.

A ``SimulationSpec`` holds everything needed to reproduce a run: the ambient
medium, the components (boxes of matter whose index follows from species
densities via Lorentz-Lorenz, or is given directly), the light source, the
sensor, checkpoint planes, the wavelength lines and numerical settings.
``grinray.build.build`` turns it into simulator objects at one line and
``grinray.runner.run`` traces it. Specs are what the editor edits, saves and loads, and
what ``grinray run spec.json`` executes. Only version 3 is read.

Expressions may use x, y, z (m, from the box centre), lam (vacuum wavelength, m),
T (K) and p (Pa). Every K and every direct n states the λ and T it is valid for.
Lengths in metres, angles in radians, densities in kg/m³, K in m³/kg.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import typing
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import numpy as np

from grinray.expr import (
    ExpressionError,
    free_names,
)
from grinray.tracer import TraceOptions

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
    """Names of the built-in example specs."""
    folder = resources.files("grinray") / "presets"
    return sorted(
        p.name.removesuffix(".json") for p in folder.iterdir() if p.name.endswith(".json")
    )


def load_preset(name: str) -> SimulationSpec:
    """A built-in example spec by name."""
    text = (resources.files("grinray") / "presets" / f"{name}.json").read_text()
    return SimulationSpec.from_json(text)
