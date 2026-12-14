"""The optical scene: an ambient medium plus non-overlapping components.

n(r) is the ambient index n_amb everywhere except inside a component's box,
where the component's own index applies (blended to n_amb at its faces, see
``grinray.component``). Components never overlap, so exactly one rule applies at
any point.
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np

from grinray.component import Component
from grinray.medium import ROOM_TEMPERATURE, STANDARD_PRESSURE
from grinray.workflow import Stage, Workflow, fmt

AMBIENT_MATCH_TOL = 1e-12  # a component's n_ambient must equal the scene's to this


class ValidityWarning(UserWarning):
    """A physical or numerical assumption of the simulation is violated."""


class OverlapError(ValueError):
    """Two component boxes overlap (``other`` = index of the one already in the scene)."""

    def __init__(self, other: int, message: str):
        self.other = other
        super().__init__(message)


def check_overlap(scene: Scene, component: Component) -> None:
    """Raise OverlapError if ``component``'s box overlaps one already in ``scene``."""
    lo, hi = component.bounds
    for j, other in enumerate(scene.components):
        olo, ohi = other.bounds
        if np.all(lo < ohi) and np.all(olo < hi):
            raise OverlapError(j, f"component '{component.name}' overlaps '{other.name}'")


class ComponentError(ValueError):
    """A component's index cannot be evaluated somewhere (``index`` = its position)."""

    def __init__(self, index: int, message: str):
        self.index = index
        super().__init__(message)


def _box_entry_distance(r, d, lo, hi):
    """Distance along d from r to box [lo, hi] (0 if inside, inf if missed)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - r) / d
        t2 = (hi - r) / d
    t_near = np.fmax.reduce(np.fmin(t1, t2), axis=-1)
    t_far = np.fmin.reduce(np.fmax(t1, t2), axis=-1)
    inside = np.all((r >= lo) & (r <= hi), axis=-1)
    hit = (t_near <= t_far) & (t_far >= 0)
    return np.where(inside, 0.0, np.where(hit, np.maximum(t_near, 0.0), np.inf))


class Scene:
    """Ambient medium with components.

    Parameters
    ----------
    n_ambient:  index everywhere outside all components.
    blend_tol:  face mismatch |n_in − n_amb| above which a ``ValidityWarning``
                says that the component's faces are ramps, not surfaces.
    """

    def __init__(self, n_ambient: float, blend_tol: float = 1e-7):
        if n_ambient <= 0:
            raise ValueError("ambient index must be positive")
        self.n_ambient = float(n_ambient)
        self.blend_tol = blend_tol
        self.components: list[Component] = []
        self.notes: list[str] = []
        self.T_ambient = ROOM_TEMPERATURE  # K, set by grinray.build
        self.p_ambient = STANDARD_PRESSURE  # Pa

    def add(self, component: Component) -> Component:
        """Add a component; warns when its faces are ramps rather than matched to ambient."""
        if not isinstance(component, Component):
            raise TypeError(f"unsupported component {type(component).__name__}")
        if abs(component.n_ambient - self.n_ambient) > AMBIENT_MATCH_TOL:
            raise ValueError("component n_ambient must equal the scene's n_ambient")
        check_overlap(self, component)
        mismatch = component.face_mismatch()
        if mismatch > self.blend_tol:
            msg = (
                f"component '{component.name}': n at its faces differs from n_ambient by up to "
                f"{mismatch:.3g}; it ramps to ambient over {component.ramp:.3g} m"
            )
            warnings.warn(msg, ValidityWarning, stacklevel=2)
            self.notes.append(msg)
            component.warnings.append(msg)
        self.components.append(component)
        return component

    def describe(self, workflow: Workflow, wavelength: float = 550e-9) -> str:
        """Add the stages that build the medium; return the key of the scene stage."""
        feeds = []
        many = len(self.components) > 1
        for i, c in enumerate(self.components):
            prev = None
            for st in c.describe():
                st = dataclasses.replace(st, key=f"component{i}.{st.key}")
                if many:
                    st.title = f"{st.title} [{i}]"
                workflow.add(st, after=prev, data="n_in(r)" if prev else "")
                prev = st.key
            feeds.append((prev, "n, ∇n, H inside the box"))
        caps = [f"{c.name}: faces h ≤ {fmt(c.face_step, 'm')}" for c in self.components]
        scene = Stage(
            key="scene",
            title="Scene",
            model="ambient n everywhere outside non-overlapping components",
            what="Combines the components into one function n(r): inside a component's box "
            "its own index applies, everywhere else the uniform ambient index (rays are "
            "straight there). Components may not overlap.",
            params={
                "n_ambient": fmt(self.n_ambient, digits=9),
                "components": str(len(self.components)),
                "step caps": "; ".join(caps) or "none",
            },
            assumptions=["the ambient medium is uniform and static"],
            code="grinray.scene.Scene",
        )
        workflow.add(scene)
        for key, data in feeds:
            workflow.edges.append((key, "scene", data))
        return "scene"

    def state(self, points: np.ndarray):
        """T and p at points: each component's fields inside its matter, ambient elsewhere
        (not blended over face ramps: only n is)."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        T = np.full(len(pts), self.T_ambient)
        p = np.full(len(pts), self.p_ambient)
        for c in self.components:
            if c.state_fields is None:
                continue
            mask, Tc, pc = c.state_at(pts)
            T[mask], p[mask] = Tc, pc
        return T, p

    def evaluate(self, points: np.ndarray, hessian: bool = False):
        """``(n, grad_n, hessian_n or None)`` at points of shape (M, 3)."""
        pts = np.asarray(points, dtype=float)
        m = len(pts)
        n = np.full(m, self.n_ambient)
        grad = np.zeros((m, 3))
        hess = np.zeros((m, 3, 3)) if hessian else None
        for i, comp in enumerate(self.components):
            sel = np.flatnonzero(comp.contains(pts))
            if sel.size:
                try:
                    cn, cg, ch = comp.evaluate(pts[sel], hessian)
                except ValueError as e:
                    raise ComponentError(i, f"component '{comp.name}': {e}") from None
                n[sel], grad[sel] = cn, cg
                if hessian:
                    hess[sel] = ch
        return n, grad, hess

    def n(self, points):
        """n at one point (3,) or at points (M, 3)."""
        return self.evaluate(np.atleast_2d(points))[0]

    def step_regions(self) -> list[tuple[np.ndarray, np.ndarray, float]]:
        return [r for c in self.components for r in c.step_regions()]

    def step_cap(self, r: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Per-ray step limit so that no thin region can be stepped over."""
        cap = np.full(len(r), np.inf)
        for lo, hi, c in self.step_regions():
            cap = np.minimum(cap, _box_entry_distance(r, d, lo, hi) + c)
        for comp in self.components:  # curved or sharp surfaces: distance-based limits
            if not (comp.sharp or comp.distances):
                continue
            ins = comp.contains(r)
            if ins.any():
                local = comp.local_step_cap(r[ins] - comp.center)
                cap[ins] = np.minimum(cap[ins], local)
            if comp.sharp and (~ins).any():
                out = ~ins
                lo, hi = comp.bounds
                cap[out] = np.minimum(cap[out], _box_entry_distance(r[out], d[out], lo, hi)
                                      + comp.face_step)  # fmt: skip
        return cap

    def in_components(self, points: np.ndarray) -> np.ndarray:
        """Which points lie in some component's box."""
        out = np.zeros(len(points), dtype=bool)
        for c in self.components:
            out |= c.contains(points)
        return out

    def content_bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        """(lo, hi) corners of the box holding every component, or None."""
        if not self.components:
            return None
        return (np.min([c.lo for c in self.components], axis=0),
                np.max([c.hi for c in self.components], axis=0))  # fmt: skip
