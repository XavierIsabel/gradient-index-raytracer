"""At-rest reference state of components under test (spec, build, physics)."""

import copy

import numpy as np
import pytest

from grinray.build import build
from grinray.materials import CATALOGUE
from grinray.spec import (
    ComponentSpec,
    RangeSpec,
    SimulationSpec,
    SpecError,
    SpeciesSpec,
    at_rest,
    load_preset,
    preset_names,
    validate,
)

COND = [RangeSpec("lam", 4e-7, 8e-7), RangeSpec("T", 250.0, 350.0)]  # test design values


def index(n: str, **kw) -> ComponentSpec:
    """A direct-n component with stated (test) conditions."""
    return ComponentSpec(mode="index", n=n, n_valid=COND, n_source="test", **kw)


def bump_spec(reference=None, under_test=True) -> SimulationSpec:
    spec = load_preset("ray_bending_bump")
    spec.components[0].under_test = under_test
    spec.components[0].reference = reference
    return spec


def paths(errors):
    return [p for p, _ in errors]


def test_reference_round_trips_and_defaults_to_none():
    spec = bump_spec({"T": "300", "n": "1.0"})
    again = SimulationSpec.from_json(spec.to_json())
    assert again == spec and again.components[0].reference == {"T": "300", "n": "1.0"}
    assert load_preset("ray_bending_bump").components[0].reference is None


def test_at_rest_merges_only_the_given_fields():
    cs = index("1.001", name="w", T="250", under_test=True, reference={"T": "293.15"})
    rest = at_rest(cs, "components[0].reference")
    assert rest.T == "293.15" and rest.n == "1.001" and rest.name == "w"
    assert rest.under_test is False and rest.reference is None


def test_reference_needs_the_component_under_test():
    errors = validate(bump_spec({}, under_test=False))
    assert ("components[0].reference", "only components under test have an at-rest state") in errors


@pytest.mark.parametrize("bad", ["300", ["T"], 3])
def test_reference_must_be_an_object(bad):
    assert "components[0].reference" in paths(validate(bump_spec(bad)))


@pytest.mark.parametrize("key", ["name", "under_test", "reference", "colour"])
def test_forbidden_and_unknown_keys_are_errors_on_their_path(key):
    assert f"components[0].reference.{key}" in paths(validate(bump_spec({key: "x"})))


def test_errors_inside_the_at_rest_state_carry_the_reference_path():
    errors = validate(bump_spec({"n": "1.0 + foo"}))
    assert "components[0].reference.n" in paths(errors)
    assert "components[0].n" not in paths(errors)


def test_nested_species_errors_carry_the_reference_path():
    sp = {**copy.deepcopy(CATALOGUE["air"].fill()), "rho": "1.2*kryptonite"}
    errors = validate(bump_spec({"mode": "species", "species": [sp]}))
    assert "components[0].reference.species[0].rho" in paths(errors)
    sp2 = {**copy.deepcopy(CATALOGUE["air"].fill()), "colour": "red"}
    errors = validate(bump_spec({"mode": "species", "species": [sp2]}))
    assert "components[0].reference.species[0].colour" in paths(errors)


def test_a_loaded_error_is_not_repeated_on_the_reference():
    spec = bump_spec({"T": "300"})
    spec.components[0].n = "1.0 + foo"
    errors = paths(validate(spec))
    assert "components[0].n" in errors
    assert not any(p.startswith("components[0].reference") for p in errors)


def test_every_preset_is_still_valid():
    for name in preset_names():
        assert validate(load_preset(name)) == [], name


def test_no_reference_leaves_the_component_out():
    built = build(bump_spec(None))
    assert built.reference_scene.components == [] and built.reference_left_out == [0]


def test_empty_reference_equals_the_loaded_scene():
    built = build(bump_spec({}))
    pts = np.random.default_rng(0).uniform(-0.01, 0.01, (200, 3)) + [0, 0, 0.02]
    n1, g1, _ = built.scene.evaluate(pts)
    n2, g2, _ = built.reference_scene.evaluate(pts)
    assert np.array_equal(n1, n2) and np.array_equal(g1, g2)
    assert built.reference_kept == [(0, [])]


def test_reference_component_is_the_at_rest_build():
    built = build(bump_spec({"n": "1.0"}))
    rest = built.reference_scene.components[0]
    assert rest is not built.scene.components[0]
    n, _, _ = built.reference_scene.evaluate(np.array([[0.0, 0.0, 0.02]]))
    assert n[0] == pytest.approx(1.0)
    assert built.reference_kept == [(0, ["n"])]


def test_components_not_under_test_are_shared():
    spec = bump_spec({})
    spec.components.append(index("1.001", name="other", center=[0.0, 0.0, 0.2]))
    built = build(spec)
    assert built.reference_scene.components[1] is built.scene.components[1]


def test_an_at_rest_overlap_is_an_error_on_the_reference():
    spec = bump_spec(None)
    spec.components.append(index("1.001", name="other", center=[0.0, 0.0, 0.2],
                                 size=[0.01, 0.01, 0.01]))  # fmt: skip
    spec.components[0].reference = {"center": [0.0, 0.0, 0.2]}
    with pytest.raises(SpecError) as e:
        build(spec)
    assert "components[0].reference" in paths(e.value.errors)
    assert "components[0]" not in paths(e.value.errors)


def test_at_rest_field_warnings_carry_the_reference_path():
    spec = bump_spec(None)
    c = spec.components[0]
    c.mode, c.species = "species", [SpeciesSpec(**{**CATALOGUE["air"].fill(), "rho": "1.2"})]
    c.species[0].K_valid = [RangeSpec(**r) for r in c.species[0].K_valid]
    c.reference = {"T": "150"}  # below the Ciddor air K range (233.15 K)
    built = build(spec)
    assert any(p.startswith("components[0].reference.") for p, _ in built.field_warnings)
    assert not any(p.startswith("components[0].") and ".reference" not in p
                   and "150" in m for p, m in built.field_warnings)  # fmt: skip


def glass_species(key="nbk7"):
    """A catalogue glass (default N-BK7: K with TIE-19, ρ from linear expansion)."""
    f = copy.deepcopy(CATALOGUE[key].fill())
    f["K_valid"] = [RangeSpec(**r) for r in f["K_valid"]]
    f["rho_valid"] = [RangeSpec(**r) for r in f.get("rho_valid", [])]
    return SpeciesSpec(**f)


def plate_spec(T: str, reference=None, glass="nbk7") -> SimulationSpec:
    """A 10 mm N-BK7 plate (sharp faces) at z = 0, collimated rays along z, sensor at 0.1 m."""
    spec = load_preset("ray_bending_bump")
    spec.components = [ComponentSpec(
        name="plate", center=[0.0, 0.0, 0.0], size=[0.02, 0.02, 0.01], ramp=1e-5, T=T,
        species=[glass_species(glass)], surface="sharp", under_test=reference is not None,
        reference=reference)]  # fmt: skip
    spec.source.center, spec.source.width, spec.source.n_u = [0.0, 0.0, -0.02], 0.004, 4
    spec.detector.center = [0.0, 0.0, 0.1]
    return spec


def n_at(T: float) -> float:
    built = build(plate_spec(repr(T)))
    return float(built.scene.evaluate(np.zeros((1, 3)))[0][0])


def test_heated_plate_against_its_at_rest_state():
    from grinray.runner import run

    G, t = 100.0, 0.01  # K/m across x, plate thickness (m)
    loaded = run(plate_spec(f"293.15 + {G}*x", reference={"T": "293.15"})).first
    cold = run(plate_spec("293.15")).first
    # (1) the reference trace is the trace of the plate at rest
    assert np.allclose(loaded.reference.hits.positions, cold.result.hits.positions,
                       rtol=0, atol=1e-12)  # fmt: skip
    # (2) thin GRIN plate: exit angle = t dn/dx = t (dn/dT) G (ambient n = 1)
    dndT = (n_at(294.15) - n_at(292.15)) / 2
    tilt = loaded.result.hits.directions[:, 0] - loaded.reference.hits.directions[:, 0]
    expected = t * dndT * G
    print(f"\ndn/dT = {dndT:.4g} /K, exit tilt {tilt.mean():.5g} rad, t·dn/dT·G = {expected:.5g}")
    assert tilt == pytest.approx(expected, rel=1e-2)


def test_the_workflow_says_what_the_reference_is():
    from grinray.runner import run

    stage = run(bump_spec({"n": "1.0"})).first.result.workflow.stage("reference")
    assert stage.params == {"bump": "at-rest state (n)"}
    stage = run(bump_spec(None)).first.result.workflow.stage("reference")
    assert stage.params == {"bump": "left out"}


def air_bump_spec(reference) -> SimulationSpec:
    """The bump as air (species, Ciddor K with ranges) under test with ``reference``."""
    spec = bump_spec(None)
    c = spec.components[0]
    c.mode, c.species = "species", [SpeciesSpec(**{**CATALOGUE["air"].fill(), "rho": "1.2"})]
    c.species[0].K_valid = [RangeSpec(**r) for r in c.species[0].K_valid]
    c.n_valid = []
    c.reference = reference
    return spec


def test_at_rest_n_without_conditions_is_an_error():
    errors = validate(air_bump_spec({"mode": "index", "n": "1.5"}))
    assert "components[0].reference.n_valid" in paths(errors)


def test_at_rest_face_mismatch_is_warned_about():
    built = build(bump_spec({"n": "1.01"}))
    assert any(w.startswith("at rest: ") and "faces" in w for w in built.warnings)


def test_problems_of_the_reference_trace_are_reported():
    from grinray.runner import run

    warnings_ = run(air_bump_spec({"T": "150"})).first.warnings
    assert any(w.startswith("reference trace: ") for w in warnings_)


def test_a_malformed_at_rest_size_is_an_error_on_the_reference():
    with pytest.raises(SpecError) as e:
        build(bump_spec({"size": [1, 2]}))
    assert "components[0].reference" in paths(e.value.errors)


def test_a_heated_fused_silica_plate_tilts_light_by_t_dn_dT_G():
    """Fused silica's dn/dT at 20 °C (8.66e-6/K at 550 nm, Waxler & Cleek) barely changes
    over the plate's ±0.5 K, so the tilt of the 100 K/m plate is t·dn/dT·G; N-BK7 tilts
    about 5.8x less."""
    from grinray.runner import run

    tilt = {}
    for glass in ("nbk7", "fused_silica"):
        r = run(plate_spec("293.15 + 100.0*x", reference={"T": "293.15"}, glass=glass)).first
        tilt[glass] = (r.result.hits.directions[:, 0] - r.reference.hits.directions[:, 0]).mean()
    print(
        f"\nexit tilt: N-BK7 {tilt['nbk7']:.4g} rad, fused silica {tilt['fused_silica']:.4g} rad, "
        f"ratio {tilt['fused_silica'] / tilt['nbk7']:.2f}"
    )
    assert tilt["fused_silica"] == pytest.approx(0.01 * 100.0 * 8.66e-6, rel=1e-2)
