"""Imaging a phase object: stops, the reference comparison and the stop check.

A stop is a thin plate at z with transmission T(x, y) (x, y from its centre).
It never bends a ray, so it is applied after the trace: every ray's power is
multiplied by clip(T, 0, 1) where it crosses the plate. The crossing is exact
because stops lie in the ambient medium (between components), where rays are
straight: the tracer records each ray's position and direction on the planes
where component boxes start and end ("segments"), and the crossing follows by
extrapolating the last state before the stop along a straight line.

The comparison traces the same rays with and without the components under
test: sensor displacement (the pattern "motion"), deflection and images.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from grinray.detector import Detector
from grinray.expr import Transmission
from grinray.rays import RayBundle
from grinray.scene import Scene
from grinray.tracer import TraceResult
from grinray.tubes import TubeStats, deposit, ray_families, tube_corners, tube_power
from grinray.validity import ValidityFlag
from grinray.workflow import Stage, fmt

PLANE_MATCH_TOL = 1e-12  # m: a segment plane is the display plane within this distance
STOP_SPAN_MIN = 1e-9  # m: the sampled extent of a stop's crossings, even for a point focus
STOP_SAMPLES = 64  # stop check: transmission samples along each side of the crossed region
STOP_OPEN = 0.5  # stop check: transmission above which a point counts as open


@dataclass
class Stop:
    """A thin plate at ``center`` that scales ray power by its transmission T(x, y)."""

    name: str
    center: np.ndarray
    transmission: Transmission

    @property
    def z(self) -> float:
        return float(self.center[2])

    def factor(self, xy: np.ndarray) -> np.ndarray:
        """clip(T, 0, 1) at world points xy (K, 2); NaN counts as 0."""
        t = self.transmission.evaluate(xy[:, 0] - self.center[0], xy[:, 1] - self.center[1])
        return np.clip(np.nan_to_num(t, nan=0.0), 0.0, 1.0)

    def describe(self) -> Stage:
        return Stage(
            key="stop", title=f"Stop {self.name}", model="thin plate, power × clip(T(x, y), 0, 1)",
            what="Multiplies the power of every ray crossing the plate by the transmission at "
            "the crossing. It does not bend rays, so it is applied after the trace.",
            params={"z": fmt(self.z, "m"), "centre x, y": f"{fmt(self.center[0])}, "
                    f"{fmt(self.center[1])} m", "T(x, y)": self.transmission.text},
            assumptions=["infinitely thin; no diffraction at its edges (see the stop check)"],
            code="grinray.imaging.apply_stops",
        )  # fmt: skip


def segment_planes(scene: Scene) -> list[float]:
    """z of every component box's start and end (where rays enter/leave ambient)."""
    return sorted({float(v) for c in scene.components for v in (c.lo[2], c.hi[2])})


@dataclass
class Segments:
    """Ray states in the ambient medium: launch, on the segment planes, final."""

    planes_z: np.ndarray  # (P,)
    launch: np.ndarray  # (M, 6) position, unit direction
    states: np.ndarray  # (M, P, 6), NaN where the ray did not reach the plane
    final: np.ndarray  # (M, 3) final positions
    final_dir: np.ndarray  # (M, 3) final unit directions


def segments(result: TraceResult, rays: RayBundle, planes_z) -> Segments:
    """Each ray's position and unit direction on the planes ``planes_z`` (recorded as
    display planes by the trace)."""
    planes_z = np.asarray(sorted(planes_z), dtype=float)
    m = len(rays)
    states = np.full((m, len(planes_z), 6), np.nan)
    for k, z in enumerate(planes_z):
        hit = np.flatnonzero(np.isclose(result.display_z, z, rtol=0, atol=PLANE_MATCH_TOL))
        if hit.size == 0:
            raise ValueError(f"segment plane z = {z} was not recorded as a display plane")
        pos, mom = result.display_positions[hit[0]], result.display_momenta[hit[0]]
        with np.errstate(invalid="ignore"):
            states[:, k, :3] = pos
            states[:, k, 3:] = mom / np.linalg.norm(mom, axis=1, keepdims=True)
    launch = np.column_stack([rays.origins, rays.directions])
    return Segments(planes_z, launch, states, result.positions.copy(), result.directions.copy())


def crossing_xy(seg: Segments, z: float) -> tuple[np.ndarray, np.ndarray]:
    """(x, y) where each ray crosses the plane z (NaN if it does not), and which rays
    turned back in z before it (excluded)."""
    pos, d = seg.launch[:, :3].copy(), seg.launch[:, 3:].copy()
    ok = pos[:, 2] <= z
    for k in np.flatnonzero(seg.planes_z <= z):
        s = seg.states[:, k]
        fin = np.isfinite(s[:, 0])
        pos[fin], d[fin] = s[fin, :3], s[fin, 3:]
        ok |= fin
    reached = seg.final[:, 2] >= z
    back = ok & reached & (d[:, 2] <= 0)
    valid = ok & reached & (d[:, 2] > 0)
    xy = np.full((len(pos), 2), np.nan)
    t = (z - pos[valid, 2]) / d[valid, 2]
    xy[valid] = pos[valid, :2] + t[:, None] * d[valid, :2]
    return xy, back


@dataclass
class StopEffect:
    """What the stops did to the rays."""

    factor: np.ndarray  # (M,) product of transmissions
    blocked_by: np.ndarray  # (M,) index of the stop that brought the power to 0, else -1
    crossings: list[np.ndarray]  # per stop (M, 2) world x, y (NaN where not crossed)
    turned_back: int


def apply_stops(stops: list[Stop], seg: Segments) -> StopEffect:
    """Multiply every ray's power by the transmission of each stop it crosses, in z order."""
    m = len(seg.launch)
    factor = np.ones(m)
    blocked = np.full(m, -1)
    crossings: list[np.ndarray] = [np.full((m, 2), np.nan)] * len(stops)
    back_any = np.zeros(m, dtype=bool)
    for i in sorted(range(len(stops)), key=lambda j: stops[j].z):
        xy, back = crossing_xy(seg, stops[i].z)
        crossings[i] = xy
        back_any |= back
        has = np.isfinite(xy[:, 0])
        t = np.ones(m)
        t[has] = stops[i].factor(xy[has])
        blocked[(blocked < 0) & (factor > 0) & (t <= 0)] = i
        factor *= t
    # rays recorded going forward can still reverse later (first crossings only are
    # recorded): any ray that ends travelling backwards may have met a stop twice
    if stops:
        back_any |= seg.final_dir[:, 2] <= 0
    return StopEffect(factor, blocked, crossings, int(back_any.sum()))


@dataclass
class StopCheck:
    """Stop diffraction: the spread λ/W of a stop's opening against the object's deflection."""

    name: str
    width: float  # W = sqrt(area where T >= 1/2 within the light's footprint)
    spread: float  # lambda / W (rad)
    median_deflection: float | None
    flagged: bool

    @property
    def text(self) -> str:
        s = f"stop {self.name}: opening W = {fmt(self.width, 'm')}, diffraction spread λ/W = " \
            f"{fmt(self.spread, 'rad')}"  # fmt: skip
        if self.median_deflection is None:
            return s + " (no reference trace to compare with)"
        s += f", median deflection by the object {fmt(self.median_deflection, 'rad')}"
        return s + (" — diffraction dominates: the ray result is not trustworthy (heuristic)"
                    if self.flagged else "")  # fmt: skip


def stop_check(stop: Stop, crossings: np.ndarray, wavelength: float,
               median_deflection: float | None, n: int = STOP_SAMPLES) -> StopCheck:  # fmt: skip
    """Opening W of ``stop`` over the light's footprint and whether its diffraction spread
    λ/W exceeds the median deflection by the object."""
    pts = crossings[np.isfinite(crossings[:, 0])]
    if len(pts) == 0:
        return StopCheck(stop.name, float("nan"), float("nan"), median_deflection, False)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    span = np.maximum(hi - lo, STOP_SPAN_MIN)
    gx, gy = np.meshgrid(np.linspace(lo[0], lo[0] + span[0], n),
                         np.linspace(lo[1], lo[1] + span[1], n))  # fmt: skip
    t = stop.factor(np.column_stack([gx.ravel(), gy.ravel()]))
    width = float(np.sqrt(np.mean(t >= STOP_OPEN) * span[0] * span[1]))
    spread = wavelength / width if width > 0 else float("inf")
    flagged = bool(median_deflection is not None and median_deflection > 0
                   and spread > median_deflection)  # fmt: skip
    return StopCheck(stop.name, width, spread, median_deflection, flagged)


LOST_LIGHT_MAX = 0.1  # flag the image when more of the tubes' power than this was dropped
MIN_TUBES = 20  # flag an image made of fewer tubes than this
DISTORTED_TUBES_MAX = 0.01  # flag the image when more than this share of its tubes is distorted


@dataclass
class Imaging:
    """The sensor images of one line, with stops applied, and the checks on them."""

    image: np.ndarray
    effect: StopEffect
    reference_image: np.ndarray | None = None
    reference_effect: StopEffect | None = None
    displacement: np.ndarray | None = None  # (K, 2) sensor (u, v) shift, object - reference
    displacement_rays: np.ndarray | None = None  # (K,) ray indices
    deflection: np.ndarray | None = None  # (K,) |direction change| (rad)
    checks: list[StopCheck] = field(default_factory=list)
    image_model: str = "ray hits (no launch grid)"
    tube_stats: TubeStats | None = None  # of the object image
    diffraction: DiffractionLimit | None = None  # check (f), object trace
    reference_diffraction: DiffractionLimit | None = None

    @property
    def blocked(self) -> int:
        return int(np.count_nonzero(self.effect.blocked_by >= 0))

    @property
    def problems(self) -> list[str]:
        out = [c.text for c in self.checks if c.flagged]
        if self.effect.turned_back:
            out.append(f"{self.effect.turned_back} rays travel backwards in z: stops may not be "
                       "applied correctly to them")  # fmt: skip
        st = self.tube_stats
        if st and st.distorted > DISTORTED_TUBES_MAX * st.deposited:
            out.append(f"sensor image: {st.distorted} of {st.deposited} ray tubes are distorted "
                       "(self-intersecting or bent); use more rays")  # fmt: skip
        if st:
            total = st.power_in + st.power_dropped
            if total > 0 and st.power_dropped > LOST_LIGHT_MAX * total:
                out.append(f"sensor image: {st.power_dropped / total:.0%} of the light is in "
                           "tubes with a ray that missed the sensor; the image is incomplete "
                           "(more rays, or a larger sensor)")  # fmt: skip
            if 0 < st.deposited < MIN_TUBES:
                out.append(f"sensor image: made of only {st.deposited} ray tubes; use more rays")
        if self.diffraction is not None:
            out.extend(self.diffraction.problems)
        if self.reference_diffraction is not None:
            out.extend(f"reference trace: {p}" for p in self.reference_diffraction.problems)
        return out

    @property
    def notes(self) -> list[str]:
        dl = self.diffraction.notes if self.diffraction is not None else []
        return [c.text for c in self.checks] + [f"{self.blocked} rays blocked by stops"] + dl


def _image(detector: Detector, res: TraceResult, factor: np.ndarray, bundle=None):
    """(image, model, stats): the tube image with each tube's stop factor the mean of its
    corners', or the hit histogram when the rays form no tubes."""
    hits = res.hits
    corners = tube_corners(bundle) if bundle is not None else np.zeros((0, 4), np.intp)
    if len(corners) == 0:
        why = ("no launch grid" if bundle is None or bundle.grid_index is None
               else "the rays form a line: no tubes")  # fmt: skip
        img = detector.image(hits, hits.weights * factor[hits.ray_index])
        return img, f"ray hits ({why})", None
    m = len(res.status)
    uv = np.full((m, 2), np.nan)
    uv[hits.ray_index] = hits.uv
    detected = np.zeros(m, dtype=bool)
    detected[hits.ray_index] = True
    power = tube_power(bundle.weights, corners, ray_families(bundle)) * factor[corners].mean(axis=1)
    img, stats = deposit(uv, corners, power, detector.width, detector.height, detector.pixels,
                         detected)  # fmt: skip
    return img, "ray tubes", stats


# --- check (f): image detail finer than the diffraction limit ---------------------------
AIRY = 0.61  # Airy radius = 0.61 λ / NA
IMAGING_RATIO = 0.25  # a family converges onto the sensor when ρ_s < this · θ_rms · L
MIN_HITS = 3  # a family needs at least this many hits to have a spot size
SUB_POWER = 0.10  # a sub-image holds at least this share of its family's power
LINK_FACTOR = 3.0  # single-linkage length, in median nearest-neighbour distances


@dataclass
class DiffractionLimit:
    """Check (f) of one trace: families focused finer than diffraction allows, and split
    images closer than their own diffraction blur (spec 2026-10-01)."""

    lam: float
    n_sensor: float
    n_imaging: int = 0
    r_airy: list[float] = field(default_factory=list)  # m, per imaging family
    spot_rms: list[float] = field(default_factory=list)  # m, per imaging family
    below: list[tuple[float, float, float]] = field(default_factory=list)  # (ρ_s, r_A, NA)
    splits: list[tuple[float, float, float]] = field(default_factory=list)  # (s, r1, r2)
    resolved: list[tuple[float, float, float]] = field(default_factory=list)
    flagged_rays: np.ndarray = field(default_factory=lambda: np.zeros(0, np.intp))

    @property
    def problems(self) -> list[str]:
        out = []
        if self.below:
            sp, ra, na = (np.array(c) for c in zip(*self.below, strict=True))
            out.append(
                f"(f) sensor diffraction limit: {len(self.below)} of {self.n_imaging} imaging "
                f"families focus to an rms spot of {_um_range(sp)} µm, below the Airy radius "
                f"r_A = {_um_range(ra)} µm (NA {_range(na)}): spot sizes and image detail "
                "finer than r_A are not physical; real spots are about r_A"
            )
        if self.splits:
            s, r1, r2 = (np.array(c) for c in zip(*self.splits, strict=True))
            out.append(
                f"(f) sensor diffraction limit: {len(self.splits)} split images with sub-images "
                f"{_um_range(s)} µm apart, closer than their diffraction blur along the split "
                f"(r_A {_um_range(r1)} and {_um_range(r2)} µm): a real camera shows one smeared "
                "spot, not separate spots"
            )
        return out

    @property
    def notes(self) -> list[str]:
        out = []
        if self.n_imaging:
            out.append(f"diffraction scale at the sensor: median r_A "
                       f"{np.median(self.r_airy) * 1e6:.3g} µm over {self.n_imaging} imaging "
                       f"families (λ {self.lam * 1e9:.1f} nm, n {self.n_sensor:.6f})")  # fmt: skip
        if self.resolved:
            s = np.array([r[0] for r in self.resolved])
            out.append(f"{len(self.resolved)} resolvable double images, sub-images "
                       f"{_um_range(s)} µm apart")  # fmt: skip
        return out


def _range(v, scale=1.0) -> str:
    lo, hi = f"{float(np.min(v)) * scale:.3g}", f"{float(np.max(v)) * scale:.3g}"
    return lo if lo == hi else f"{lo}–{hi}"


def _um_range(v) -> str:
    return _range(v, 1e6)


def _angles(d: np.ndarray, w: np.ndarray) -> np.ndarray:
    m = w @ d
    m = m / np.linalg.norm(m)
    return np.arccos(np.clip(d @ m, -1.0, 1.0))


def _rms(dev: np.ndarray, w: np.ndarray) -> float:
    return float(np.sqrt(w @ (dev**2).sum(axis=1) / w.sum()))


def _link_groups(uv: np.ndarray, link: float) -> list[np.ndarray]:
    """Hits grouped by connected cells of a grid of size ``link`` (neighbouring cells
    joined): single linkage to within a factor 2√2, in O(N) memory."""
    cells = np.floor(uv / link).astype(np.int64)
    uniq, inv = np.unique(cells, axis=0, return_inverse=True)
    index = {(int(c[0]), int(c[1])): i for i, c in enumerate(uniq)}
    parent = list(range(len(uniq)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (cx, cy) in enumerate(index):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                j = index.get((cx + dx, cy + dy))
                if j is not None:
                    parent[find(i)] = find(j)
    root = np.array([find(i) for i in range(len(uniq))])[np.ravel(inv)]
    return [np.flatnonzero(root == r) for r in np.unique(root)]


def _sub_image_pairs(uv, d, w, detector, lam, n_sensor, link_floor):
    """(s, r1, r2) for each pair of sub-images of one family: single-linkage groups of its
    hits holding ≥ SUB_POWER of its power; r_k = 0.61 λ/(n sin θ_k), θ_k half the range of
    the group's direction components along the separation e (in the sensor plane)."""
    from scipy.spatial import cKDTree

    nn = cKDTree(uv).query(uv, k=2)[0][:, 1]
    link = max(LINK_FACTOR * float(np.median(nn)), link_floor)
    groups = [q for q in _link_groups(uv, link) if w[q].sum() >= SUB_POWER * w.sum()]
    out = []
    for i, a in enumerate(groups):
        for b in groups[i + 1 :]:
            ca, cb = w[a] @ uv[a] / w[a].sum(), w[b] @ uv[b] / w[b].sum()
            sep = float(np.linalg.norm(cb - ca))
            spread = max(_rms(uv[a] - ca, w[a]), _rms(uv[b] - cb, w[b]))
            if sep <= max(spread, link):  # one group surrounds the other: no split
                continue
            e2 = (cb - ca) / sep
            e3 = e2[0] * detector.u + e2[1] * detector.v
            r = []
            for q in (a, b):
                c = np.arcsin(np.clip(d[q] @ e3, -1.0, 1.0))
                half = 0.5 * float(c.max() - c.min())
                r.append(AIRY * lam / (n_sensor * np.sin(half)) if half > 0 else np.inf)
            out.append((sep, r[0], r[1]))
    return out


def diffraction_limit(res: TraceResult, bundle: RayBundle | None, detector: Detector,
                      lam: float, n_sensor: float = 1.0,
                      factor: np.ndarray | None = None) -> DiffractionLimit:  # fmt: skip
    """Check (f) on one trace (see the spec): per family of rays from one source point that
    converges onto the sensor, compare its rms spot with the Airy radius 0.61 λ/(n sin θ),
    θ the largest angle of its hit directions about their mean; then look for sub-images
    closer than their diffraction blur along the split."""
    out = DiffractionLimit(lam, n_sensor)
    hits = res.hits
    if bundle is None or hits is None or len(hits) == 0:
        return out
    fam = ray_families(bundle)
    fam = np.zeros(len(bundle), np.intp) if fam is None else fam
    f_hit = fam[hits.ray_index]
    passed = np.ones(len(hits)) if factor is None else np.asarray(factor)[hits.ray_index]
    flagged = []
    for f in np.unique(f_hit):
        k = np.flatnonzero((f_hit == f) & (passed > 0))  # light blocked by stops is gone
        if len(k) < MIN_HITS:
            continue
        w = hits.weights[k].astype(float) * passed[k]
        w = w / w.sum() if w.sum() > 0 else np.full(len(k), 1.0 / len(k))
        uv, d = hits.uv[k], hits.directions[k]
        rho = float(np.sqrt(w @ ((uv - w @ uv) ** 2).sum(axis=1)))
        ang = _angles(d, w)
        theta_rms = float(np.sqrt(w @ ang**2))
        launch = bundle.origins[hits.ray_index[k]]
        L = float(np.linalg.norm(hits.positions[k] - launch, axis=1).mean())
        if not rho < IMAGING_RATIO * theta_rms * L:
            continue
        na = n_sensor * float(np.sin(ang.max()))
        r_a = AIRY * lam / na
        out.n_imaging += 1
        out.r_airy.append(r_a)
        out.spot_rms.append(rho)
        bad = rho < r_a
        if bad:
            out.below.append((rho, r_a, na))
        for sep, r1, r2 in _sub_image_pairs(uv, d, w, detector, lam, n_sensor, r_a / 4):
            if sep < r1 + r2:
                out.splits.append((sep, r1, r2))
                bad = True
            else:
                out.resolved.append((sep, r1, r2))
        if bad:
            flagged.append(hits.ray_index[k])
    out.flagged_rays = np.concatenate(flagged) if flagged else np.zeros(0, np.intp)
    return out


def analyze(stops, detector, obj, ref, wavelength, bundle=None, n_sensor=1.0) -> Imaging:
    """Apply the stops to both traces and compare them. obj, ref: (TraceResult, Segments);
    ``bundle`` (the launched rays) gives the tubes of the sensor images."""
    res, seg = obj
    eff = apply_stops(stops, seg)
    img, model, stats = _image(detector, res, eff.factor, bundle)
    im = Imaging(image=img, effect=eff, image_model=model, tube_stats=stats)
    im.diffraction = diffraction_limit(res, bundle, detector, wavelength, n_sensor, eff.factor)
    if len(im.diffraction.flagged_rays):
        hit = np.isin(res.hits.ray_index, im.diffraction.flagged_rays)
        res.hits.flags[hit] |= ValidityFlag.DIFFRACTION_LIMIT
    median = None
    if ref is not None:
        rres, rseg = ref
        reff = apply_stops(stops, rseg)
        im.reference_diffraction = diffraction_limit(rres, bundle, detector, wavelength, n_sensor,
                                                     reff.factor)  # fmt: skip
        im.reference_image = _image(detector, rres, reff.factor, bundle)[0]
        im.reference_effect = reff
        common, io, ir = np.intersect1d(res.hits.ray_index, rres.hits.ray_index,
                                        return_indices=True)  # fmt: skip
        im.displacement_rays = common
        im.displacement = res.hits.uv[io] - rres.hits.uv[ir]
        im.deflection = np.linalg.norm(res.hits.directions[io] - rres.hits.directions[ir], axis=1)
        median = float(np.median(im.deflection)) if len(common) else None
    base = im.reference_effect or eff
    im.checks = [stop_check(s, base.crossings[i], wavelength, median) for i, s in enumerate(stops)]
    return im
