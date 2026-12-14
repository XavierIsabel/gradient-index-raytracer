# Physics, assumptions and checks

The reference behind the README. It lists every model, every assumption the code makes and every validity check.

## Physics and numerics

**Ray equations.** State: position **r**, ray vector **p** = n·(unit direction),
so |**p**| = n, and the optical path length (OPL). With s the geometric arc
length:

```
dr/ds   = p / n
dp/ds   = ∇n
dOPL/ds = n
```

**Integrator.** An embedded Dormand–Prince 5(4) Runge–Kutta pair, vectorised
over rays, with its own adaptive step for every ray:
- **Per-unit-step error control.** A step of length h may err by at most
  tol·h/S, where S is the scene's path-length scale (by default the diagonal
  of the world box). This keeps the accumulated error over a whole path below
  tol.
- **Default tolerances over a whole path:**
  - OPL: λ0/1000.
  - Position: λ0/100.
  - Ray direction (the part of **p** perpendicular to the ray): 1e-9.
- **Thin regions are never jumped over.** Inside a component's face ramps
  h ≤ l_r/5; inside components built from sampled data h ≤ dx/2. A step that starts outside such a region may reach at
  most one cap-length into it.
- **|p| is corrected after every step.** The tracer records the drift
  | |**p**| − n(**r**) |, then rescales **p** so that |**p**| = n.

**Sensor images from ray tubes.** Four neighbouring rays of the launch grid enclose a
patch of the beam, a tube. On the sensor the tube's power (each ray's weight split evenly
among its tubes) is spread uniformly over the quadrilateral of its four rays, and each
pixel receives the exactly computed overlap. So a uniform beam gives a uniform image
whatever the ray and pixel counts, a focus a bright spot, a defocused background dot a blur
disk. Pixels hold power (W), so a focus stays finite; a folded tube (after a focus) counts
over its area; a tube with a ray that missed the sensor is dropped and its power reported;
a tube's stop transmission is the mean of its rays'. More than 1 % of tubes distorted
(self-intersecting, concave or nearly flat) is flagged: use more rays. So is an image
whose tubes lost more than 10 % of their power (a ray missed the sensor: the image is
incomplete) and one made of fewer than 20 tubes. A line of rays (one row) has no tubes, and
its image stays the ray hits (said in the legend). The editor draws the same images live
(golden-tested against Python) and shows the exact hits on request. Each image is drawn on
its own grey scale (white = its brightest pixel, stated in the legend in W/pixel); "same
scale" puts with object and reference on one scale to compare their brightness (the legend
gives the other image's maximum as a fraction of white), and "log" shows 4 decades below
white.
The collimated beam puts its rays at the corners of its `n_u` × `n_v` cells.

**Wavelength lines.** A spec lists one or more lines (vacuum wavelength λ and a weight,
kept for spectra later). A run builds the scene at each line, with λ substituted as a
number into every formula, and traces the same rays once per line; results, reports and
saved arrays are per line. The λ-dependent checks and tolerances use each line's λ.

**Medium from density.** Lorentz–Lorenz, with the specific refraction K
(m³/kg) at the line's λ (and the local T, p):

```
(n² − 1)/(n² + 2) = K·ρ      →      n = √((1 + 2Kρ)/(1 − Kρ))
```

- K·ρ ≥ 1 raises an error.
- For a mixture, Kρ is replaced by Σ Kᵢρᵢ.
- T and p are fields of the component (expression or `.npy`); ρ and K may use them,
  and the chain rule through T(x, y, z) and p(x, y, z) keeps ∇n and the Hessian exact.
- `grinray.materials` is a catalogue of published formulas. Picking one writes
  K = (n² − 1)/((n² + 2)·ρ_ref) as a visible expression with its ranges and source:

| Material | Source | λ range | Check against a printed value |
|---|---|---|---|
| air (dry, 450 ppm CO₂) | Ciddor 1996 | 230–1690 nm | NIST EMT at 633 nm, 20 °C: 1.3e-8 |
| N₂ | Peck & Khanna 1966 | 468–2059 nm | n − 1 at 546 nm, 0 °C: 6e-9 |
| He | Mansfield & Peck 1969 | 480–2059 nm | n − 1 at 546 nm, 0 °C: exact |
| water | IAPWS R9-97 + Kell 1975 ρ(T) | 200–1100 nm, 0–100 °C | IAPWS table, 589 nm, 0 °C: 7e-7 |
| N-BK7, F2 | SCHOTT (air-relative, converted to absolute) + TIE-19 dn/dT (below) | 365–1014 nm (Sellmeier 300/320–2500 nm), −100…+140 °C | n_d 3.5e-8 / 1.4e-7, n_F − n_C 6e-8 / 2e-7 |
| fused silica | Malitson 1965 + Waxler & Cleek 1973 Δn(T) (below) | 400–1600 nm, −200…650 °C | Corning 7980 n_F − n_C: 2.5e-6; W&C Table 7: ≤ 5e-8/K; Leviton & Frey dn/dT: ≤ 0.4e-6/K |
| CaF₂ | Malitson 1963 | 230–9700 nm | Crystran table (4 decimals) |
| sapphire (ordinary ray) | Malitson & Dodge 1972 + Lange & Duncan 1993 dn/dT (below) | 400–700 nm, 20–500 °C | Lange & Duncan n_o(633 nm) 1.7659: 4e-5; Malitson 1962 fit: 1.5e-5; dn/dT 11.7e-6/K: exact |
| PMMA, polycarbonate, polystyrene | Sultanova et al. 2009 | 437–1052 nm | measured n_d (±0.001) |

  Ar, CO₂ and O₂ were left out: no printed value to check against, or
  coefficients that could not be verified. A constant K is still allowed, but it must
  state the λ and T it holds for.

**Thermo-optic term (N-BK7, F2).** These two glasses carry the SCHOTT TIE-19 (Aug 2023)
temperature dependence, so their K is valid for T as well as λ:

```
n_abs(λ, T) = n_abs,20(λ) + Δn_abs(λ, ΔT)
Δn_abs = (n² − 1)/(2n) · [ D0·ΔT + D1·ΔT² + D2·ΔT³ + (E0·ΔT + E1·ΔT²)/(λ² − λ_TK²) ]
```

- n_abs,20(λ): the absolute index at 20 °C (the air-relative Sellmeier converted with Ciddor air).
- ΔT = T − 293.15 K.
- λ: the **vacuum** wavelength in µm (lam·10⁶), as in TIE-19.
- n in the prefactor: n_abs,20. Using the relative catalogue index instead changes Δn by
  ≤ 7e-7 (F2, 365 nm, +120 K), below TIE-19's ±5e-7/K precision.
- D0, D1, D2, E0, E1, λ_TK: per-glass constants printed in the SCHOTT data sheet (N-BK7
  catalogue p. 13, F2 p. 62); the tests compare the formula with the data sheet's dn_abs/dT
  and dn_rel/dT tables (+20/+40 °C, 1060 nm, e and g lines).
- Validity: −100…+140 °C and 0.3650–1.014 µm. The ranges are a conjunction with the
  Sellmeier range, so the glass is valid for λ 365–1014 nm; glass at 1064 or 1550 nm warns.
- It is **paired with linear expansion** ρ(T) = ρ_ref·(1 − 3α(T − 293.15 K)) (N-BK7: ρ_ref =
  2510 kg/m³, α = 7.1e-6 /K; F2: 3600 kg/m³, 8.2e-6 /K for −30/+70 °C; the density range is
  that of α, 243.15–343.15 K). K = LL(n_abs)/ρ(T), so K·ρ(T) reproduces n(λ, T) exactly
  whatever ρ does; the ρ range only warns that the density itself is extrapolated.

**Thermo-optic term (fused silica).** dn/dT of fused silica is not constant: it is
8.6e-6/K at 20 °C and 13.8e-6/K at 400 °C. Waxler & Cleek 1973 (J. Res. NBS 77A, 755)
measured Δn(T) at 587.6 nm from −200 to 650 °C on four brands (Corning 7940 among them,
all equal within error) and fitted a cubic (their Table 5); the λ dependence is the shape
of Corning's dn/dT dispersion (HPFS 7980 data sheet, 20–25 °C):

```
n(λ, T) = n_Malitson(λ) + r(λ)·10⁻⁴·[g(t) − g(20)]
g(t)    = 8.16638e-2·t + 1.04124e-4·t² − 5.59781e-8·t³      (t = T − 273.15 K, in °C)
r(λ)    = F(λ)/F(0.5876),  F = 9.390590 + 0.235290/λ² − 1.318560e-3/λ⁴ + 3.028870e-4/λ⁶
```

- λ: vacuum wavelength in µm. r = 1.08 at 400 nm, 0.99 at 633 nm, 0.94 at 1600 nm.
- Assumptions (not stated in the sources): Waxler & Cleek's Δn is absolute (their Fizeau
  fringes count n·t inside the plate; their 0.87e-5/K at 25 °C matches the absolute value
  of Leviton & Frey), and the dispersion shape of dn/dT is the same at every T.
- Checks: Waxler & Cleek Table 7 (−200…650 °C) to ≤ 5e-8/K; Leviton & Frey 2006
  (arXiv:0805.0091, absolute, Corning 7980) at 295 K, 0.4–1.6 µm, 0.2–0.4e-6/K below them,
  and at 200 K to 0.03e-6/K; Corning's 10.0e-6/K (relative to N₂, 632.8 nm) to 0.12e-6/K.
- Toyoda & Yabe 1983 (J. Phys. D 16, L97), used in an earlier version, measured from room
  temperature to 400 °C and reported n linear in T; their Fig. 1 is a 20–400 °C average
  (12.7e-6/K at 633 nm) and lies 1.0–1.3e-6/K above Waxler & Cleek's average (0.4–0.7 if
  their n is relative to heated air). Waxler & Cleek's n(T) departs from a straight line
  by 2.5e-4 over that range, more than Toyoda & Yabe's stated 1e-4 index error. Used as a
  room-temperature dn/dT, their value was 45 % too high. Their points stay as checks
  (tolerance 1.5e-6/K).
- The density stays 2200 kg/m³: the measured Δn(T) already contains the expansion.

**Thermo-optic term (sapphire).** Ordinary ray only (light along the c axis of a c-cut
  part; birefringence n_e − n_o ≈ −0.008 is not modelled). n(T) =
  n_Malitson-Dodge(λ, 20 °C) + 11.7e-6/K·(T − 20 °C): the linear coefficient of Lange &
  Duncan 1993 (APL Tech. Dig. 14(1), 12; C-cut, 633 nm, in vacuum, 23–500 °C, ±0.2e-6/K),
  taken independent of λ (the CRC handbook gives the same 11.7e-6/K at 457.9 nm). Their
  quadratic term is left out: the printed −0.0050e-9/°C² is negligible, but their own
  Eq. (9b) with their Table 2 gives ≈ −3.5e-9/°C² (dn/dT falling to ≈ 8.2e-6/K at
  500 °C): an unresolved inconsistency in the source, about ±30 % in dn/dT near 500 °C.
  ρ is constant (3980 kg/m³; the measured n(T) contains the expansion).

CaF₂ and the three plastics stay at room temperature (293.15 ± 5 K; CaF₂
292.15–302.15 K) and get no expansion entry: no verified dn/dT or α was found for them. Water keeps IAPWS K with the Kell ρ(T); gases keep K within Ciddor's / Peck's
stated T range. Outside its range, a formula is reported, not silently used.

**Equations of state.** A species' density can be picked from a menu (Equation of state). It
writes ρ(T, p) as a visible expression with its ranges and source:

| Kind | ρ | Range | Source |
|---|---|---|---|
| ideal gas, one per catalogue gas | ρ = p·M/(R·T) | T 150–1000 K, p 0–1e6 Pa | M: molar mass of the gas; R = 8.314462618 J/(mol K) (CODATA 2018); compressibility neglected (Z − 1 ≈ −4e-4 for air at 15 °C, 1 atm) |
| water, 1 atm | Kell 1975 polynomial ρ(T) | T 273.15–423.15 K, p 0.9–1.2 bar | Kell, J. Chem. Eng. Data 20, 97, Eq. 16 ("valid from 0 to 150 °C"); compressibility ≈ 4.6e-10 /Pa changes ρ by < 1e-5 in the p band |
| linear expansion, N-BK7 and F2 | ρ_ref·(1 − 3α(T − T_ref)) | T 243.15–343.15 K | SCHOTT data sheet α(−30/+70 °C) |
| constant | a number you edit | none | no T or p dependence |

Symbols: ρ density (kg/m³), p pressure (Pa), T temperature (K), M molar mass (kg/mol), R gas
constant, α linear expansion coefficient (1/K), ρ_ref the density at T_ref (293.15 K).
The T and p of a component are fields like ρ: expressions of x, y, z or `.npy` files, with
profile menus in the editor; the side view and cross-section can shade n − n_amb, T − T_amb
or p − p_amb. T and p are not blended across a smooth face ramp (a point takes its
component's T and p where it is inside the shape, ambient elsewhere); only n is blended.

**Components.** A component is an axis-aligned box. Inside it n_in(x, y, z) is
either Lorentz–Lorenz of its species (each a density expression or `.npy` file
and a K) or given directly (expression or file). Expressions use x, y, z in
metres from the box centre and are differentiated symbolically (SymPy), so ∇n
and the Hessian are exact; files go through the B-spline. Towards all six faces
n blends to ambient:

```
n = n_amb + W·(n_in − n_amb),   W = Π_axes S((s/2 + u)/l_r)·S((s/2 − u)/l_r)
```

with S the C² smoothstep and l_r the component's ramp width.

**Curved components.** A component can be bounded by curved surfaces inside its box:
`shape = surfaces` (front z = f₁(x, y), back z = f₂(x, y), e.g. a lens from two spherical
caps) or `shape = region` (inside where g(x, y, z) > 0: a sphere, a cylinder, …). Each
surface is either **smooth** (n ramps to ambient over the ramp width, measured with the
first-order distance g/|∇g|) or **sharp**: n jumps at the surface and the tracer cuts the
step a few picometres before it (root-finding on stage 6 of the Dormand–Prince step,
the first point to reach the surface, so no stage straddles the jump), nudges the ray
across, then applies Snell's law in vector form (the part of **p**
along the surface is conserved; total internal reflection when √(n₂² − |p_t|²) is
imaginary). Near sharp surfaces steps are limited to max(distance estimate, ramp/5), so a
feature thinner than ramp/5 can be missed. The tests check Snell's law to 1e-16, total
internal reflection, a thin plate's sideways shift (also for gas-like steps Δn = 0.01 and
0.001) and a thick biconvex lens's back focal
distance against the lensmaker's formula.

## Physical assumptions

Every assumption the code makes:

1. **Geometric optics.** Light is a set of rays. Interference, diffraction and
   wave effects are ignored in propagation; checks (a) and (b) below measure
   how badly that fails.
2. **Scalar, one wavelength per line.** No polarization. Each wavelength line is traced
   separately (incoherently); dispersion comes from K(λ) and n(λ) formulas. A K or n
   used outside its stated λ range is flagged per line.
3. **No scattering, no absorption.** Ray weight (power) is constant along a
   ray. Sharp surfaces refract or totally reflect without Fresnel losses (item 17).
4. **Static medium.** A single snapshot; the index does not change during
   propagation.
5. **Lorentz–Lorenz holds**, with K per species from its stated formula at the
   line's λ (and T, p where the formula has them); K does not depend on density.
   Mixture refractions add (Σ Kᵢρᵢ).
6. **Tubes are straight-sided.** Within a tube the map from launch patch to sensor is
   taken as linear (a quadrilateral), and a stop edge cutting through a tube is resolved
   only at the tube scale. Both improve with more rays; strongly distorted tubes are flagged.
7. **No thermal expansion of geometry.** ρ(T) can describe a heated solid's lower
   density, but boxes and surfaces keep their size. A warning on the component's T field
   (`components[i].T`) says so when a species' ρ is a linear-expansion entry and T ≠ T_ref
   anywhere in the box (uniform or not), or when ρ is any other expression linear in T and
   T varies over the box. Example, a heated N-BK7 plate of thickness t in air, source and
   detector fixed: the expanded glass would displace ambient, so the optical path changes by
   about ((n − n_amb)·α + dn/dT)·t·ΔT, and the geometry part (n − n_amb)·α·t·ΔT is missing.
   With the code's own values at the e line (546.07 nm) and 20 °C (catalogue N-BK7 n = 1.5191
   and α = 7.1e-6 /K, catalogue air n_amb = 1.0003) that is (n − n_amb)·α ≈ 0.519 · 7.1e-6 ≈
   3.7e-6 /K, against dn_abs/dT ≈ 1.6e-6 /K (N-BK7's TIE-19 formula, mean over 20–40 °C):
   the missing part is about 2.3 times the simulated one.
8. **Ideal gas** in the example and the plume presets: ρ = p·M/(R·T) at uniform
   pressure, with the catalogue air K (Ciddor) paired with the ideal-gas density.
   Compressibility is neglected. Both plume presets exceed Ciddor's stated T range
   (233.15–373.15 K; the plume reaches 600 K) and say so (check e).
9. **Smoothing of sampled data.** Sampled values (from `.npy` files) are the
   control points of an approximating cubic B-spline spanning the box, not
   interpolated. n is C² and never leaves the data range, but it's smoothed: at
   a node the spline equals (n₋₁ + 4n₀ + n₊₁)/6 along each axis, a bias of
   about (dx²/6)·n″. Linear data is reproduced exactly except in the outermost
   cells. Structure narrower than about 2dx is not represented. Expressions are
   evaluated exactly.
10. **The ambient medium is uniform** (index n_amb) everywhere outside the
   components, so rays travel in straight lines there.
11. **Smooth components have no surfaces.** A smooth component ramps to n_amb over its
   ramp width at all its faces (C², see *Components*). A face whose inner index differs
   from n_amb by more than `blend_tol` (1e-7) raises a `ValidityWarning` saying that
   this face is a ramp, not a surface. A too-short ramp is caught by check (a). Sharp
   components are item 17.
12. **Components don't overlap.** Overlapping boxes raise an error.
13. **Only stops block light.** There are no mounts or housings: light passing beside
    a component is not blocked (stops are item 18). A GRIN rod is a component with
    the direct index n0(1 − g²ρ²/2) in a box of 2a × 2a × (L + l_r); the
    paraxial helper `GrinRodLens` finds g as the smallest root of
    n_amb/f = n0·g·sin(gL) (f = 1/(n0 g sin gL) when n_amb = 1; back-focal
    distance n_amb/(n0 g tan gL)).
14. **Paraxial imaging helper.** `image_plane_z` and `magnification` use 2×2
    ray-transfer matrices in reduced coordinates (y, n·dy/dz):
    - free space in n_amb, then the GRIN rod matrix;
    - the ramps are replaced by sharp faces at z_entry and z_exit;
    - every other component is ignored (treated as ambient).
15. **Sources.**
    - **Grids:** all sources launch rays on deterministic structured grids.
      Angular grids are square grids in (tan θx, tan θy), masked to a circular
      cone.
    - **Weights:** weights carry cos³θ, the solid angle of a tangent-space
      cell, so every cone has uniform radiant intensity.
    - **Background plane:** each point emits a small cone, optionally aimed at
      a point (the lens centre). Its weight follows the texture pattern.
16. **Detector.**
    - **Stopping:** rays stop where they cross the detector's infinite plane,
      located to about 1e-13·S by root-finding on the step length.
    - **Binning:** only hits inside the pixel rectangle are binned. Intensity
      is the sum of ray weights per pixel: ray density, not a wave
      calculation.
17. **Optical axis is z** for the checkpoint planes, the crossing analysis,
    the editor's side view and the paraxial helper.
18. **Sharp surfaces are ideal interfaces:** no Fresnel reflection losses (power is
    unchanged), no diffraction at their edges; Snell's law assumes the surface is flat on
    the wavelength scale, so crossings where the radius of curvature is below 100 λ are
    reported.
19. **Stops are ideal thin plates** that only multiply a ray's power by clip(T, 0, 1)
    where it crosses them. They are applied after the trace from the rays' straight
    segments in the ambient medium (recorded on the planes where components start and
    end), so the result is exact; rays that turn back in z before a stop are not stopped
    and are counted. Edge diffraction is not modelled (see the stop check).
20. **Rays leaving the world box are EXITED.** The world box encloses the
    sources, components and detector plus a 5% margin.

## Validity checks

Each check is computed along every ray, stored per ray (`result.flags`,
`max_eta`, `fresnel_ratio`, also copied into `DetectorHits`), summarised in
`result.report`, and raised as a `ValidityWarning` when it fails.

| Check | What is computed | Meaning when flagged |
|---|---|---|
| **a. Slow variation** (`SLOW_VARIATION`) | η = (λ0/n)·\|∇n\|/n at every accepted step; per-ray maximum. Flag if η > `eta_max` (0.01). | n changes appreciably within one wavelength, so the ray (eikonal) approximation is invalid there. Partial reflection and wave effects matter. Example: a lens ramp shorter than about 50 wavelengths. |
| **b. Diffraction** (`DIFFRACTION`, heuristic) | For each contiguous stretch of non-uniform medium inside a component: G = ∫∇⊥n ds and Hs = ∫P·H·P ds, where ⊥ and P mean perpendicular to the ray. Then w = \|G\|/‖Hs‖ (spectral norm) and Fresnel distance F = w²/λ0. A feature counts only if the phase it imprints across its width, 2π\|G\|w/λ0, is at least `diffraction_phase_min` (0.1 rad). Flag if the ray travels farther than F after the most restrictive feature. | The feature is so small that its diffraction spreads light by more than its own size before the detector. The ray result near there is not trustworthy. |
| **c. Ray crossing / caustics** (`RAY_CROSSING`, `CAUSTIC`) | Needs a structured launch grid and `checkpoints` (z planes; rays are interpolated to each plane). For each quad of neighbouring rays, the affine map J from one plane to the next is built from the quad diagonals. Rays crossed if det J < 0 (the signed area changed sign) or trace J < 0 with det J > 0 (both axes flipped, as at a point focus, where the signed area keeps its sign). A caustic is an area below `caustic_tol` (0.01) × its first value. | A focus or caustic lies between the planes. Near it, intensity from ray density diverges and is wrong; in reality diffraction caps it. The report lists the z-intervals and the (x, y) centroid of each crossing region. |
| **Stop diffraction** (per stop, heuristic) | W = √(area where T ≥ ½) over the light's footprint at the stop; diffraction spreads light by about λ/W. Flag when λ/W exceeds the median deflection the object under test causes. | The stop's effect on the image is dominated by diffraction, which rays do not model; e.g. a knife edge or slit much narrower than the light's footprint. Without a reference, λ/W is reported only. |
| **d. Ray-count noise** (report) | Rays per detector pixel and relative noise 1/√N (median and worst over lit pixels). | Image fluctuations smaller than this come from ray sampling, not physics. The verdict warns when the median exceeds `noise_max` (0.1). |
| **e. T and p ranges** (`STATE_RANGE`) | Each K, ρ and direct n states T and p ranges (a conjunction). **Build time:** on a 17³ grid over each component's box (points in the shape or on its boundary, faces included, so a linear T reports its true extremes; a shape thinner than the grid spacing is sampled again with 1025 points along each axis, and if still no point lies in it a warning on `components[i].T` says the box-wide check could not sample it), "somewhere in the box T a–b K" outside a range raises a warning carrying the field's spec path; T ≤ 0 or p < 0 anywhere is an error on that field (p = 0 is a vacuum). The ambient's K and ρ ranges are checked at its T and p (warnings on `ambient.species[j].K_valid` / `rho_valid`, or `ambient.n_valid`). **Along the rays:** the T and p fields are evaluated at accepted step ends; per ray and component the min and max are kept, and a ray is flagged when they leave a range (rays that never enter a component are not counted). **Also:** a K that assumes a ρ (`K_assumes_rho`) differing from the species' ρ (compared symbolically), and the no-thermal-expansion warning (assumption 7). | The formula is used outside the conditions it was published for. The report gives counts per component with the observed span. Known result: both plume presets exceed Ciddor's T range (build time "T 300–600 K somewhere in the box"; about 8.8k rays flagged along the rays). |
| **f. Sensor diffraction limit** (`DIFFRACTION_LIMIT`) | Rays from one source point form a family (`ray_families`). A family converges onto the sensor when its rms spot ρ_s < 0.25·θ_rms·L (θ_rms: rms angle of its directions about their mean, L: mean path from launch). Then r_A = 0.61·λ/(n_s·sin θ), θ the largest angle about the mean, n_s the index at the sensor. Flag when ρ_s < r_A. Families split into sub-images (single linkage, link max(3 × median neighbour distance, r_A/4), groups ≥ 10 % of the power) are flagged when two sub-images lie closer than r_A,1 + r_A,2, each r_A,k from half the range of its directions along the split; wider splits are noted as resolvable double images. Runs on both traces; the run's workflow lists r_A. | The image shows detail finer than the optics can resolve: geometric spots below r_A, or a double image a real camera would blur into one spot. r_A is a scale estimated from ray directions, not a diffraction calculation. Known result: the `grin_lens_focus` preset (sensor at the paraxial focus, spherical aberration, rms 11 µm) does not warn; at its best focus (about 2 µm) it does (r_A 4.25 µm). |
| **Numerics** (report) | Maximum drift \|\|p\| − n\|/n before correction, rays that FAILED (step underflow), rays that hit the iteration cap. | Large drift or failures mean the tolerances or step caps need attention. |

### How the checks deviate from a naive reading of the spec, and why

- **The diffraction feature size is integrated along the ray, not taken
  point by point.** Evaluated locally, |∇⊥n|/‖H‖ is tiny inside any thin
  planar ramp crossed at an angle (a lens face). That flagged thousands of
  rays even though a planar ramp only refracts. Integrated over the ramp, the
  transverse curvature is zero and the false flag goes away. For a Gaussian
  bump the integrated w is about σ, as intended.
- **Check b now runs on GRIN profiles too, and misreads them near the
  axis.** With one component type there is no "lens" to exclude. A smooth
  quadratic profile imprints a lens-like phase, for which |G|/‖Hs‖ is the
  distance from the axis, not a feature size. For the test rod (f = 50 mm)
  rays 20–160 µm from the axis are flagged although nothing small is there;
  rays closer (phase below 0.1 rad) or farther out are not. A better
  criterion is an open question. `GrinRodLens.diffraction_spot` computes
  the aperture estimate λ0/(2·NA) for comparison.
- **A crossing is detected from the affine map, not only a sign change.** At
  a point focus both transverse axes flip, which is a 180° rotation. The
  signed area keeps its sign, so a pure sign-change test misses the most
  common focus.
- **Only the direction error of p is controlled.** Error along **p** only
  changes |**p**|, which the projection |**p**| → n(**r**) removes exactly.
  Controlling it as well made thin ramps cost ~10× more steps without changing
  any result. The drift is still recorded (check c in the tests).
- **Background-plane quads join rays from the same point** (its angular grid),
  so a crossing means rays from one object point got out of order. Rays
  sharing an angle index from different points converge on the lens by
  construction when the cones are aimed at it.

## The example: a hot-air plume, a dot background and a GRIN lens

`examples/hot_air_plume.py`:
- **Ambient air:** 300 K and 101325 Pa. K_air is the catalogue's air (Ciddor 1996) at
  550 nm, which gives n_amb ≈ 1.000267.
- **Plume:** a 10 cm cube grid with dx = 1 mm. T = 300 K plus a Gaussian hot
  spot peaking at 600 K with σ = 1.5 cm, converted to density through the
  ideal-gas law.
- **Background:** a random-dot plane 30 cm behind the plume centre, with 64×64
  points each emitting a 13-ray cone aimed at the lens.
- **Lens:** the GRIN lens (n0 = 1.5, a = 12.5 mm, L = 20 mm, f = 100 mm,
  l_r = 50 µm) with its entry face 25 cm after the plume centre. It has no
  mount, so the edge rays of each cone that miss the rod reach the sensor
  unfocused.

The scene is traced twice: with the sensor at the paraxial image of the
background, then at the image of the plume centre plane. Each run is compared
against the same rays traced without the plume.

**Why the raw difference images look like noise.** The plume bends light by at most
about 240 µrad, which shifts a background dot's image on the sensor by about 15 µm, a small
fraction of a pixel (0.55 mm in the script, 0.27 mm in the app). A sub-pixel shift barely
changes pixel brightness except where a dot straddles a pixel edge. The real signal is
each dot's *position*: the app's Plume walkthrough computes per-dot displacements from
the rays themselves and shows that they follow the BOS formula
shift = bending × (plume-to-background distance) × |magnification| (the traced shifts are
about 9% below this idealised formula, which assumes all bending happens in one plane).

**Why the plume nearly vanishes when it is in focus.** The plume is
transparent: it only bends rays. It doesn't absorb or emit light. Focused on
the plume's centre plane, each point there is imaged to one sensor point. All
rays that pass through that object point reconverge at the same image point
no matter how the plume bent them, so the light arrives at the same pixels
and the image barely changes. What remains comes from the plume's finite depth
(parts of it are out of focus) and from second-order effects.

Focused on the background, the rays that left one dot were deflected by the
plume on the way. They reconverge at a point displaced by (deflection angle) ×
(plume-to-background distance) × magnification, so the dot pattern is visibly
distorted. This is the principle of background-oriented schlieren. The small
signal at plume focus is physics, not a bug; the example quantifies it as the
RMS of (with plume − without plume) divided by the mean image level.

