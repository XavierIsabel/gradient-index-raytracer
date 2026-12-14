"""Simulation specs (JSON v3), presets, saved runs and the command line."""

import copy
import json

import numpy as np
import pytest

from grinray.build import build
from grinray.cli import main as cli
from grinray.materials import CATALOGUE
from grinray.runner import run
from grinray.spec import (
    AmbientSpec,
    ComponentSpec,
    LineSpec,
    RangeSpec,
    SimulationSpec,
    SpecError,
    SpeciesSpec,
    load_preset,
    preset_names,
    validate,
)
from grinray.store import list_runs, load_run, save_run, save_spec, slug

COND = [RangeSpec("lam", 4e-7, 8e-7), RangeSpec("T", 250.0, 350.0)]  # test design values
AIR_K = SpeciesSpec(label="air", rho="1.2", K="2.26e-4",
                    K_valid=[RangeSpec("lam", 5.5e-7, 5.5e-7), RangeSpec("T", 288.15, 288.15)],
                    K_source="test constant")  # fmt: skip


def air(**kw) -> SpeciesSpec:
    """The catalogue's air (Ciddor) as a species; ``kw`` overrides fields (e.g. rho)."""
    f = CATALOGUE["air"].fill()
    f["K_valid"] = [RangeSpec(**r) for r in f["K_valid"]]
    return SpeciesSpec(**{**f, **kw})


def index(n: str, **kw) -> ComponentSpec:
    """A direct-n component with stated (test) conditions."""
    return ComponentSpec(mode="index", n=n, n_valid=COND, n_source="test", **kw)


def gas(**kw) -> ComponentSpec:
    return ComponentSpec(species=[air(rho="1.2")], **kw)


def spec_with(**comp):
    return SimulationSpec(components=[ComponentSpec(species=[copy.deepcopy(AIR_K)], **comp)])


def test_spec_round_trips_through_json():
    spec = load_preset("plume_bos_background")
    again = SimulationSpec.from_json(spec.to_json())
    assert again == spec and again.version == 3
    assert isinstance(again.components[0], ComponentSpec)
    assert isinstance(again.components[0].species[0], SpeciesSpec)


def test_version_2_files_are_refused_with_a_clear_message():
    data = json.loads(load_preset("grin_lens_focus").to_json())
    data["version"] = 2
    with pytest.raises(SpecError, match="spec version 2 is not supported"):
        SimulationSpec.from_dict(data)


def test_old_keys_are_rejected_by_name():
    data = json.loads(load_preset("grin_lens_focus").to_json())
    data["options"]["wavelength"] = 5.5e-7
    with pytest.raises(SpecError, match=r"options\.wavelength"):
        SimulationSpec.from_dict(data)


def test_missing_keys_take_their_defaults():
    data = json.loads(load_preset("grin_lens_focus").to_json())
    del data["options"]["noise_max"]
    assert SimulationSpec.from_dict(data).options.noise_max == 0.1


def test_k_and_direct_n_need_lam_and_T_ranges():
    bad = spec_with()
    bad.components[0].species[0].K_valid = [RangeSpec("lam", 4e-7, 7e-7)]
    paths = dict(validate(bad))
    assert "T" in paths["components[0].species[0].K_valid"]
    s = SimulationSpec(components=[ComponentSpec(mode="index", n="1.5", n_valid=[])])
    assert "components[0].n_valid" in dict(validate(s))


def test_forbidden_symbols_are_reported_on_their_path():
    s = spec_with()
    s.components[0].species[0].K = "2.26e-4*(1 + x)"
    s.components[0].species[0].rho = "1.2*lam/5.5e-7"
    paths = dict(validate(s))
    assert "x" in paths["components[0].species[0].K"]
    assert "lam" in paths["components[0].species[0].rho"]


def test_wavelengths_must_be_metres_and_present():
    s = spec_with()
    s.wavelengths = [LineSpec(550.0)]
    assert "metres" in dict(validate(s))["wavelengths[0].lam"]
    s.wavelengths = []
    assert "wavelengths" in dict(validate(s))


def test_every_preset_is_valid_version_3():
    for key in preset_names():
        spec = load_preset(key)
        assert spec.version == 3 and validate(spec) == [], key
        assert SimulationSpec.from_json(spec.to_json()) == spec


def test_build_at_a_line_uses_that_wavelength():
    s = SimulationSpec(wavelengths=[LineSpec(486.13e-9), LineSpec(656.27e-9)],
                       components=[ComponentSpec(mode="index", n="1.5 + 1e-14/lam**2",
                           n_valid=[RangeSpec("lam", 4e-7, 7e-7), RangeSpec("T", 250, 350)])])  # fmt: skip
    b0, b1 = build(s, line=0), build(s, line=1)
    c = [0.0, 0.0, 0.0]
    assert b0.scene.n([c])[0] == pytest.approx(1.5 + 1e-14 / 486.13e-9**2)
    assert b1.scene.n([c])[0] == pytest.approx(1.5 + 1e-14 / 656.27e-9**2)
    assert b0.options.wavelength == 486.13e-9 and b1.lam == 656.27e-9


def test_ambient_must_be_uniform():
    s = SimulationSpec(ambient=AmbientSpec(T="300 + x", mode="species", species=[AIR_K]))
    with pytest.raises(SpecError) as e:
        build(s)
    assert "uniform" in dict(e.value.errors)["ambient.T"]


def test_plume_preset_matches_the_hand_written_density():
    b = build(load_preset("plume_bos_background"))
    T = "300.0 + (600.0 - 300.0)*exp(-(x**2/(2*0.015**2) + y**2/(2*0.015**2) + z**2/(2*0.015**2)))"
    from grinray.component import ExpressionScalar

    rho = ExpressionScalar(f"101325.0*0.0289641/(8.314462618*({T}))")
    u = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.005]])
    comp = b.scene.components[0]
    L = comp.species[0].k.evaluate(u, False)[0] * rho.evaluate(u, False)[0]
    assert comp.inner(u, False)[0] == pytest.approx(np.sqrt((1 + 2 * L) / (1 - L)), rel=1e-14)


@pytest.mark.parametrize("name", preset_names())
def test_every_preset_builds(name):
    built = build(load_preset(name))
    assert len(built.rays) > 0 and built.detector.width > 0


def test_file_components_use_the_file_shape_and_spacing(tmp_path):
    rho = np.full((11, 11, 11), 1.1766)
    np.save(tmp_path / "rho.npy", rho)
    comp = ComponentSpec(mode="species", species=[air(rho_file="rho.npy")],
                         spacing=1e-3, ramp=2e-3)  # fmt: skip
    built = build(SimulationSpec(components=[comp]), base_dir=tmp_path)
    lo, hi = built.scene.components[0].bounds
    assert np.allclose(hi - lo, 0.01)


def test_errors_carry_the_path_of_the_offending_input():
    bad = SimulationSpec(components=[
        ComponentSpec(name="a", species=[air(rho="1.2*foo")]),
        index("exp(", name="b"),
        ComponentSpec(name="c", center=[0.0, 0.0, 0.2], species=[air(K="2e-4*kryptonite")]),
    ])  # fmt: skip
    with pytest.raises(SpecError) as e:
        build(bad)
    paths = [p for p, _ in e.value.errors]
    assert "components[0].species[0].rho" in paths
    assert "components[1].n" in paths
    assert "components[2].species[0].K" in paths


def test_overlap_is_reported_on_both_components():
    spec = SimulationSpec(components=[gas(name="a"), gas(name="b")])
    with pytest.raises(SpecError) as e:
        build(spec)
    paths = [p for p, _ in e.value.errors]
    assert "components[1]" in paths and "components[0]" in paths  # both boxes are marked
    assert all("overlaps" in m for _, m in e.value.errors)


def test_run_save_and_load(tmp_path):
    spec = load_preset("grin_lens_imaging")
    r = run(spec, display_planes=[-0.1, -0.05])
    assert {-0.1, -0.05} <= set(r.first.result.display_z.tolist())  # plus the segment planes
    folder = save_run(r, tmp_path)
    loaded = load_run(folder)
    assert loaded.spec == spec
    assert loaded.summary["n_rays"] == len(r.first.built.rays)
    assert np.array_equal(loaded.data["hit_opl"], r.first.result.hits.opl)


def test_cli_new_run_and_list(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli(["new", "demo", "--preset", "ray_bending_bump"]) == 0
    assert (tmp_path / "simulations" / "demo.json").exists()
    assert cli(["run", "simulations/demo.json", "--runs", str(tmp_path / "runs")]) == 0
    assert list_runs(tmp_path / "runs")
    assert slug("a b/c") == "a_b_c"
    save_spec(load_preset("ray_bending_bump"), tmp_path / "x")
    capsys.readouterr()


@pytest.mark.parametrize(
    ("patch", "path"),
    [({"n_v": 5, "height": 0.0}, "source.height"), ({"n_u": 5, "width": 0.0}, "source.width")],
)
def test_rows_of_rays_on_a_zero_size_source_are_rejected(patch, path):
    spec = load_preset("ray_bending_bump")
    for k, v in patch.items():
        setattr(spec.source, k, v)
    with pytest.raises(SpecError) as e:
        build(spec)
    assert [p for p, _ in e.value.errors] == [path]
    assert "same" in e.value.errors[0][1]


def test_a_single_row_may_have_zero_height():
    spec = load_preset("ray_bending_bump")  # 15 rays in x, 1 in y, height 0
    assert len(build(spec).rays) == 16  # 15 cells -> 16 corner rays


from grinray.spec import StopSpec


def test_stop_errors_have_paths():
    spec = load_preset("grin_lens_focus")
    rod = spec.components[0]
    spec.stops = [StopSpec(name="bad", transmission="step(z)"),
                  StopSpec(name="inside", center=[0.0, 0.0, rod.center[2]])]  # fmt: skip
    with pytest.raises(SpecError) as e:
        build(spec)
    paths = dict(e.value.errors)
    assert "'z'" in paths["stops[0].transmission"]
    assert "inside component" in paths["stops[1]"]


def test_run_traces_a_reference_without_the_objects_under_test():
    spec = load_preset("ray_bending_bump")
    spec.components[0].under_test = True
    r = run(spec).first
    assert r.reference is not None and r.built.reference_scene.components == []
    assert np.abs(r.imaging.displacement).max() > 0
    spec.components[0].under_test = False
    assert run(spec).first.reference is None


def test_stops_in_a_run_and_in_the_saved_folder(tmp_path):
    spec = load_preset("ray_bending_bump")
    spec.components[0].under_test = True
    spec.stops = [StopSpec(name="half", center=[0.0, 0.0, 0.05], transmission="step(x)")]
    r = run(spec)
    first = r.first
    assert 0 < first.imaging.blocked < len(first.built.rays)
    folder = save_run(r, tmp_path)
    assert (folder / "reference_image.npy").exists() and (folder / "displacement.npz").exists()
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["lines"][0]["blocked"] == first.imaging.blocked and summary["reference"]
    assert load_run(folder).spec.stops[0].transmission == "step(x)"


def test_curved_shapes_build_and_report_errors_on_their_fields():
    lens = index("1.5", name="lens", size=[0.012, 0.012, 0.004],
                         shape="surfaces", surface="sharp",
                         front="-0.002 + 0.05 - sqrt(0.05**2 - x**2 - y**2)",
                         back="0.002 - (0.05 - sqrt(0.05**2 - x**2 - y**2))")  # fmt: skip
    ball = index("1.3", name="ball", center=[0, 0, 0.03], size=[0.01] * 3,
                 shape="region", region="0.004**2 - x**2 - y**2 - z**2")  # fmt: skip
    built = build(SimulationSpec(components=[lens, ball]))
    a, b = built.scene.components
    assert a.sharp and len(a.surfaces) == 2 and not b.sharp and len(b.surfaces) == 1
    bad = SimulationSpec(components=[
        gas(name="x", shape="surfaces", front="foo", back="1"),
        gas(name="y", center=[0, 0, 0.05], shape="region", region="exp("),
        gas(name="z", center=[0, 0, 0.1], surface="glassy"),
    ])  # fmt: skip
    with pytest.raises(SpecError) as e:
        build(bad)
    paths = [p for p, _ in e.value.errors]
    assert paths == ["components[0].front", "components[1].region", "components[2].surface"]


def test_a_sharp_shape_thinner_than_its_step_floor_is_warned_about():
    plate = index("1.5", name="foil", size=[0.02, 0.02, 0.01], ramp=1e-3,
                  shape="surfaces", surface="sharp", front="-0.00002", back="0.00002")  # fmt: skip
    built = build(SimulationSpec(components=[plate]))
    assert any("thinner" in w for w in built.warnings)


def test_a_constant_k_run_at_another_wavelength_warns():
    s = spec_with()
    s.wavelengths = [LineSpec(5.5e-7), LineSpec(4.861e-7)]
    # the fixture's T range (288.15 K) also trips the box-wide T check: only λ is tested here

    def lam_msgs(b):
        return [w for w in b.warnings if "valid for" in w and "in the box" not in w]

    assert not lam_msgs(build(s, line=0))
    w = lam_msgs(build(s, line=1))
    assert len(w) == 1 and "486.1 nm" in w[0] and "air" in w[0]


def test_sampled_direct_n_in_a_multi_line_run_warns_but_builds(tmp_path):
    np.save(tmp_path / "n.npy", np.full((5, 5, 5), 1.4))
    cond = [RangeSpec("lam", 5.5e-7, 5.5e-7), RangeSpec("T", 293.15, 293.15)]
    s = SimulationSpec(wavelengths=[LineSpec(5.5e-7), LineSpec(6.5e-7)],
                       components=[ComponentSpec(mode="index", file="n.npy", n_valid=cond)])  # fmt: skip
    b = build(s, base_dir=tmp_path, line=1)
    assert b.scene.n([[0.0, 0.0, 0.0]])[0] == pytest.approx(1.4)
    assert any("650.0 nm" in w for w in b.warnings)


def test_ambient_outside_its_wavelength_range_warns():
    s = SimulationSpec(wavelengths=[LineSpec(4e-7)],
                       ambient=AmbientSpec(n="1.0003", n_valid=[RangeSpec("lam", 5e-7, 6e-7),
                                                                 RangeSpec("T", 290, 300)]))  # fmt: skip
    assert any("ambient" in w and "400.0 nm" in w for w in build(s).warnings)


def test_grin_presets_keep_their_index_at_550_nm():
    b = build(load_preset("grin_lens_focus"))
    comp = b.scene.components[0]
    u = np.array([[0.001, 0.0, 0.0]])
    expected = 1.5 * (1 - 26.43418987325748**2 * 1e-6 / 2)
    assert comp.inner(u, False)[0][0] == pytest.approx(expected, rel=1e-15)


def test_describe_lists_sources_and_ranges():
    stage = build(load_preset("plume_bos_background")).scene.components[0].describe()[0]
    text = " ".join(f"{k} {v}" for k, v in stage.params.items())
    assert "Ciddor" in text and "ideal gas" in text and "nm" in text


def test_run_traces_every_line_and_saves_a_leading_line_axis(tmp_path):
    s = load_preset("ray_bending_bump")
    s.wavelengths = [LineSpec(4.861e-7), LineSpec(6.563e-7)]
    r = run(s)
    assert [ln.lam for ln in r.lines] == [4.861e-7, 6.563e-7]
    tracer = r.lines[1].result.workflow.stage("tracer")
    assert tracer.params["wavelength λ0"].startswith("6.563")
    folder = save_run(r, tmp_path)
    saved = load_run(folder)
    assert [ln["lam"] for ln in saved.lines] == [4.861e-7, 6.563e-7]
    assert len(saved.report) == 2 and saved.image.shape[0] == 2
    m = len(r.first.built.rays)
    assert saved.data["positions"].shape == (2, m, 3)
    hits = [len(ln.result.hits.opl) for ln in r.lines]  # ragged: one row per hit, tagged
    assert np.bincount(saved.data["hit_line"], minlength=2).tolist() == hits
    assert any(w.startswith("486.1 nm: ") for w in r.warnings) == bool(r.lines[0].warnings)


def test_a_sampled_temperature_field_caps_steps_like_any_sampled_field(tmp_path):
    g = np.linspace(-1, 1, 17)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    np.save(tmp_path / "T.npy", 300 + 300 * np.exp(-(X**2 + Y**2 + Z**2) * 4))
    s = load_preset("plume_bos_background")
    s.components[0].T, s.components[0].T_file = "", "T.npy"
    comp = build(s, base_dir=tmp_path).scene.components[0]
    dx = comp.size[0] / 16
    assert any(c == pytest.approx(dx / 2) for _, _, c in comp.step_regions())
    text = " ".join(comp.describe()[0].params.values())
    assert "B-spline" in text or "spline" in text


@pytest.mark.parametrize(("patch", "path"), [
    (lambda d: d["wavelengths"][0].update(lam="550e-9"), "wavelengths[0].lam"),
    (lambda d: d["wavelengths"][0].update(lam=None), "wavelengths[0].lam"),
    (lambda d: d["wavelengths"][0].update(weight="1"), "wavelengths[0].weight"),
    (lambda d: d["components"][0]["n_valid"][0].update(min="5e-7"), "components[0].n_valid[0].min"),
])  # fmt: skip
def test_numbers_of_the_wrong_type_are_reported_on_their_path(patch, path):
    data = json.loads(load_preset("ray_bending_bump").to_json())
    patch(data)
    errors = dict(validate(SimulationSpec.from_dict(data)))
    assert path in errors and "number" in errors[path]


def test_plume_presets_report_air_K_outside_its_T_range():
    # planning ruling 6: the plume peaks at 600 K, beyond Ciddor's T range for air
    b = build(load_preset("plume_bos_background"))
    assert any("somewhere in the box" in w and "T 233.15–373.15 K" in w for w in b.warnings)
