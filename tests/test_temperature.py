"""Temperature: SCHOTT n(λ, T) through a heated slab, and the T/p range checks."""

import numpy as np
import pytest

from grinray.build import build
from grinray.materials import CATALOGUE
from grinray.ranges import pair_mismatch
from grinray.runner import run
from grinray.spec import AmbientSpec, RangeSpec, SimulationSpec, SpecError, SpeciesSpec, load_preset
from grinray.validity import ValidityFlag

# SCHOTT N-BK7 data sheet (TIE-19 coefficients), typed here independently of materials.py
D0, D1, D2, E0, E1, LTK = 1.86e-6, 1.31e-8, -1.37e-11, 4.34e-7, 6.27e-10, 0.17
T_HOT = 313.15
SLAB_CENTER_Z = 0.006  # the 10 mm slab spans z = 1 .. 11 mm: downstream of the source (z = -1 mm)


def bk7_slab(T: str = "293.15", surface: str = "sharp") -> SimulationSpec:
    """A 10 mm thick N-BK7 block (20 x 20 mm) in the chromatic lens preset's air.

    The slab lies wholly between the collimated source (z = -1 mm) and the detector, and the
    beam (along z) crosses its faces at normal incidence.
    """
    d = load_preset("chromatic_lens").to_dict()
    c = d["components"][0]
    c.update(
        shape="box",
        front="",
        back="",
        surface=surface,
        T=T,
        size=[0.02, 0.02, 0.01],
        center=[0.0, 0.0, SLAB_CENTER_Z],
    )
    c["species"][0].update(CATALOGUE["nbk7"].fill())
    return SimulationSpec.from_dict(d)


def n_inside(spec, line=0):
    b = build(spec, line=line)
    point = np.array([[0.0, 0.0, SLAB_CENTER_Z]])
    return b.lam, float(b.scene.evaluate(point)[0][0])


def tie19(n0, lam, dT):
    l2 = (lam * 1e6) ** 2
    return (n0**2 - 1) / (2 * n0) * (D0 * dT + D1 * dT**2 + D2 * dT**3
                                     + (E0 * dT + E1 * dT**2) / (l2 - LTK**2))  # fmt: skip


@pytest.mark.parametrize("line", [0, 1, 2])
def test_heated_bk7_slab_has_schott_n_of_lambda_and_T(line):
    lam, n20 = n_inside(bk7_slab("293.15"), line)
    _, n40 = n_inside(bk7_slab(repr(T_HOT)), line)
    expected = n20 + tie19(n20, lam, T_HOT - 293.15)
    print(
        f"\n[BK7 {lam * 1e9:.1f} nm] n(20 °C) = {n20:.8f}, n(40 °C) = {n40:.8f}, "
        f"TIE-19 {expected:.8f}, mean dn/dT = {(n40 - n20) / 20 * 1e6:.3f}e-6/K"
    )
    assert n40 == pytest.approx(expected, abs=1e-12)


def test_heated_slab_delays_the_optical_path_by_dn_times_thickness():
    """OPL through the 10 mm slab at 40 °C minus at 20 °C = Δn·t (geometry not expanded)."""
    _, n20 = n_inside(bk7_slab("293.15"))
    _, n40 = n_inside(bk7_slab(repr(T_HOT)))
    opl = []
    for T in ("293.15", repr(T_HOT)):
        hits = run(bk7_slab(T)).lines[0].result.hits
        opl.append(float(np.median(hits.opl)))
    got, want = opl[1] - opl[0], (n40 - n20) * 0.01
    print(f"\n[slab OPL] ΔOPL = {got:.4e} m, Δn·t = {want:.4e} m")
    assert got == pytest.approx(want, rel=1e-3)


HOT_SPOT = "293.15 + 300*exp(-(x**2 + y**2 + z**2)/(2*0.002**2))"


def test_box_wide_range_check_warns_on_the_ranges_path():
    b = build(bk7_slab(HOT_SPOT))  # 593 K at the centre: beyond TIE-19's 413.15 K
    paths = dict(b.field_warnings)
    msg = paths["components[0].species[0].K_valid"]
    print("\n" + msg)
    assert "somewhere in the box" in msg and "T 293.15–593.15 K" in msg
    assert "T 173.15–413.15 K" in msg
    assert msg in b.warnings
    assert "components[0].species[0].K_valid" not in dict(build(bk7_slab("350")).field_warnings)


def test_T_not_positive_is_a_spec_error_on_T():
    with pytest.raises(SpecError) as e:
        build(bk7_slab("293.15 - 400*exp(-(x**2 + y**2 + z**2)/(2*0.002**2))"))
    ((path, msg),) = e.value.errors
    assert path == "components[0].T" and "> 0 K" in msg


@pytest.mark.parametrize(
    ("assumed", "rho", "differs"),
    [
        ("2510.0*(1 - 3*7.1e-06*(T - 293.15))", "2510.0*(1 - 3*7.1e-06*(T - 293.15))", False),
        ("2510", "2510.0", False),
        ("2*T*1000", "1000*T*2", False),
        ("2510.0*(1 - 3*7.1e-06*(T - 293.15))", "2510", True),
        ("", "2510", False),  # nothing assumed (gases)
    ],
)
def test_pair_mismatch_compares_after_simplification(assumed, rho, differs):
    assert pair_mismatch(assumed, rho) is differs


def test_pair_mismatch_warning_sits_on_rho():
    spec = bk7_slab()
    spec.components[0].species[0].rho = "2510"
    msg = dict(build(spec).field_warnings)["components[0].species[0].rho"]
    assert "paired with ρ = 2510.0*(1 - 3*7.1e-06*(T - 293.15))" in msg


def test_expansion_warning_for_non_reference_or_non_uniform_T():
    assert "components[0].T" not in dict(build(bk7_slab("293.15")).field_warnings)
    for T in (repr(T_HOT), "293.15 + 1000*x"):
        msg = dict(build(bk7_slab(T)).field_warnings)["components[0].T"]
        print("\n" + msg)
        assert "geometry is not expanded" in msg
        assert "(n − n_amb)·α·t·ΔT" in msg and "displace" in msg  # not n·α·t·ΔT


def _range_problems(spec):
    res = run(spec).lines[0].result  # TraceResult: per-ray flags, report
    return res.report.state_range_problems, res


def test_ray_check_fires_only_for_rays_through_the_hot_spot():
    probs, ln = _range_problems(bk7_slab(HOT_SPOT))  # σ = 2 mm, rays across the lens aperture
    print("\n" + "\n".join(probs))
    (k_prob,) = [s for s in probs if "K of" in s and "T 173.15–413.15 K" in s]
    assert "where the light went" in k_prob
    # N-BK7's paired density is stated for T 243.15–343.15 K: checked too
    assert any("ρ of" in s and "T 243.15–343.15 K" in s for s in probs)
    n_flag = int(np.count_nonzero(ln.flags & ValidityFlag.STATE_RANGE))
    assert 0 < n_flag < len(ln.flags)  # rays far from the axis stay below 343 K
    assert ln.report.n_state_range == n_flag
    n_k = int(k_prob.split(" rays", 1)[0])
    assert 0 < n_k <= n_flag
    assert all("inf" not in s for s in probs)
    assert all(s in ln.report.problems for s in probs)


def test_ray_check_is_quiet_inside_the_ranges():
    probs, ln = _range_problems(bk7_slab("293.15 + 30*exp(-(x**2 + y**2)/(2*0.003**2))"))
    assert probs == [] and ln.report.n_state_range == 0
    assert not np.any(ln.flags & ValidityFlag.STATE_RANGE)


def _small_plume():
    spec = load_preset("plume_bos_background")
    spec.source.n_u = spec.source.n_v = 5  # 5 x 5 dots: the full preset takes ~19 s
    return spec


def test_pressure_is_checked_and_a_missing_p_range_is_skipped():
    spec = _small_plume()
    spec.components[0].p = "2e5"  # air K is valid up to 1.4e5 Pa
    probs, _ = _range_problems(spec)
    print("\n" + "\n".join(probs))
    assert any("K of" in s and "outside p 1e+04–1.4e+05 Pa" in s for s in probs)
    spec.components[0].species[0].K_valid = [r for r in spec.components[0].species[0].K_valid
                                             if r.var != "p"]  # fmt: skip
    probs, _ = _range_problems(spec)
    # (the source text itself mentions 101325 Pa, so look for the range, not for "Pa")
    assert not any("outside p " in s for s in probs)
    assert any("K of" in s and "T 233.15–373.15 K" in s for s in probs)  # T still checked


def _component(spec):
    return build(spec).scene.components[0]


def test_box_span_includes_the_faces():
    """A linear T over the 20 mm slab spans ±10 K: the faces are sampled too."""
    lo, hi = _component(bk7_slab("293.15 + 1000*x")).box_state["T"]
    print(f"\n[box span] T {lo:.4f}–{hi:.4f} K")
    assert lo == pytest.approx(283.15, abs=1e-9) and hi == pytest.approx(303.15, abs=1e-9)


def thin_plate(T: str, front: float = 5e-5, back: float = 2e-4) -> SimulationSpec:
    """The chromatic lens box (12 x 12 x 4 mm) holding a flat N-BK7 plate between grid planes
    of the 17³ box grid (z spacing 0.25 mm): 0.15 mm thick by default."""
    d = load_preset("chromatic_lens").to_dict()
    c = d["components"][0]
    c.update(shape="surfaces", front=repr(front), back=repr(back), T=T)
    return SimulationSpec.from_dict(d)


def test_thin_plate_still_gets_its_box_wide_range_warning():
    b = build(thin_plate("500"))
    comp = b.scene.components[0]
    assert comp.box_state["T"] == pytest.approx((500.0, 500.0))
    paths = dict(b.field_warnings)
    assert "T 500–500 K" in paths["components[0].species[0].K_valid"]
    msg = paths["components[0].T"]
    print("\n" + msg)
    assert "nan" not in msg and "ΔT = 207 K" in msg


def test_thin_plate_T_not_positive_is_a_spec_error():
    with pytest.raises(SpecError) as e:
        build(thin_plate("-5"))
    ((path, msg),) = e.value.errors
    assert path == "components[0].T" and "> 0 K" in msg


def test_unsampled_shape_is_reported_not_silent():
    """A 1 µm plate between the planes of even the refined grid: say so, never print nan."""
    b = build(thin_plate("500", front=1e-6, back=2e-6))
    paths = dict(b.field_warnings)
    msg = paths["components[0].T"]
    print("\n" + msg)
    assert "could not sample" in msg and msg in b.warnings
    assert all("nan" not in m for _, m in b.field_warnings)


def test_ambient_rho_ranges_are_checked():
    spec = bk7_slab()
    water = CATALOGUE["water"].fill()
    spec.ambient = AmbientSpec(mode="species", p="5e5", species=[SpeciesSpec(**{
        k: [RangeSpec(**r) for r in v] if k.endswith("_valid") else v
        for k, v in water.items()})])  # fmt: skip
    msg = dict(build(spec).field_warnings)["ambient.species[0].rho_valid"]
    print("\n" + msg)
    assert "ρ of 'water (liquid)'" in msg and "p " in msg


def test_p_negative_is_a_spec_error_and_p_zero_is_a_vacuum():
    spec = bk7_slab()
    spec.components[0].p = "-1"
    with pytest.raises(SpecError) as e:
        build(spec)
    ((path, msg),) = e.value.errors
    assert path == "components[0].p" and "Pa" in msg
    spec.components[0].p = "0"
    build(spec)
