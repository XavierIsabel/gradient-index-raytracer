"""Server: preview helpers and HTTP API."""

import json

import numpy as np
import pytest

from grinray.build import build
from grinray.materials import CATALOGUE
from grinray.server.preview import (
    MAX_PIXELS,
    decode,
    encode,
    extent,
    pixel_slice,
    side_slice,
    volume,
    xy_slice,
)
from grinray.spec import load_preset


def test_extent_covers_components_source_and_sensor_with_margin():
    built = build(load_preset("ray_bending_bump"))
    lo, hi = extent(built)
    c = built.scene.components[0]
    assert np.all(lo < c.lo) and np.all(hi > c.hi)
    assert lo[2] < built.rays.origins[:, 2].min()
    assert hi[2] > built.detector.center[2]
    assert np.all(hi - lo >= 1e-3)


def test_slices_and_volume_match_scene_evaluate():
    built = build(load_preset("ray_bending_bump"))
    scene, (lo, hi) = built.scene, extent(built)
    side = side_slice(scene, lo, hi, 0.0, nz=40, nx=20)
    assert side.shape == (20, 40) and side.dtype == np.float32
    z = np.linspace(lo[2], hi[2], 40)[17]
    x = np.linspace(lo[0], hi[0], 20)[9]
    assert side[9, 17] == pytest.approx(scene.n([[x, 0.0, z]])[0] - scene.n_ambient, abs=1e-7)
    vol = volume(scene, lo, hi, shape=(10, 8, 6))
    assert vol.shape == (10, 8, 6)
    xy = xy_slice(scene, lo, hi, 0.02, n=16)
    xs, ys = np.linspace(lo[0], hi[0], 16), np.linspace(lo[1], hi[1], 16)
    assert xy[5, 7] == pytest.approx(scene.n([[xs[7], ys[5], 0.02]])[0] - scene.n_ambient, abs=1e-7)
    back = decode(encode(side))
    assert np.array_equal(back, side)


def test_pixel_slices_sample_n_at_pixel_centres_of_the_window():
    built = build(load_preset("ray_bending_bump"))
    scene = built.scene
    # side view: h = z, v = x at y = cut; row 0 = v0 (bottom)
    img = pixel_slice(scene, "xz", 0.001, (0.0, 0.04, -0.01, 0.01), 40, 20)
    assert img.shape == (20, 40) and img.dtype == np.float32
    z, x = 0.0 + 17.5 * 0.04 / 40, -0.01 + 9.5 * 0.02 / 20
    want = scene.n([[x, 0.001, z]])[0] - scene.n_ambient
    assert img[9, 17] == pytest.approx(want, abs=1e-7)
    # cross-section: h = x, v = y at z = cut
    img = pixel_slice(scene, "xy", 0.02, (-0.01, 0.01, -0.005, 0.005), 16, 8)
    assert img.shape == (8, 16)
    x, y = -0.01 + 7.5 * 0.02 / 16, -0.005 + 5.5 * 0.01 / 8
    want = scene.n([[x, y, 0.02]])[0] - scene.n_ambient
    assert img[5, 7] == pytest.approx(want, abs=1e-7)


def test_pixel_slices_are_capped():
    scene = build(load_preset("ray_bending_bump")).scene
    img = pixel_slice(scene, "xy", 0.02, (-0.01, 0.01, -0.01, 0.01), 4000, 2000)
    assert img.size <= MAX_PIXELS
    assert img.shape[1] / img.shape[0] == pytest.approx(2, rel=0.01)


from fastapi.testclient import TestClient

from grinray.server.app import create_app


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(tmp_path))


def test_presets_materials_and_default_spec(client):
    presets = client.get("/api/presets").json()
    assert any(p["key"] == "ray_bending_bump" for p in presets)
    spec = client.get("/api/presets/ray_bending_bump").json()
    assert spec["version"] == 3
    mats = client.get("/api/materials").json()
    assert any(m["key"] == "air" and "Ciddor" in m["source"] for m in mats)
    assert client.get("/api/presets/nope").status_code == 404


def test_preview_returns_side_and_volume(client):
    spec = client.get("/api/presets/ray_bending_bump").json()
    r = client.post("/api/preview", json={"spec": spec, "y_cut": 0.0})
    assert r.status_code == 200
    body = r.json()
    assert decode(body["side"]).shape == (256, 512)
    assert decode(body["volume"]).shape == (96, 64, 64)
    assert body["n_ambient"] == 1.0
    s = client.post("/api/slice", json={"spec": spec, "z": 0.02}).json()
    assert decode(s["slice"]).shape == (256, 256)


def test_slice_endpoint_takes_a_window_and_pixel_count(client):
    spec = client.get("/api/presets/ray_bending_bump").json()
    body = {"spec": spec, "plane": "xz", "cut": 0.0, "window": [0.0, 0.04, -0.01, 0.01],
            "nx": 300, "ny": 150}  # fmt: skip
    s = client.post("/api/slice", json=body).json()
    assert decode(s["slice"]).shape == (150, 300)
    assert s["plane"] == "xz" and s["window"] == [0.0, 0.04, -0.01, 0.01]
    body.update(plane="xy", cut=0.02, nx=64, ny=32)
    s = client.post("/api/slice", json=body).json()
    assert decode(s["slice"]).shape == (32, 64)
    body.update(nx=10**5, ny=10**5)
    s = client.post("/api/slice", json=body).json()
    assert decode(s["slice"]).size <= 1_500_000
    assert client.post("/api/slice", json={**body, "plane": "yz"}).status_code == 422


def test_preview_errors_have_paths(client):
    spec = client.get("/api/presets/ray_bending_bump").json()
    spec["components"][0]["n"] = "exp("
    r = client.post("/api/preview", json={"spec": spec})
    assert r.status_code == 422
    assert r.json()["errors"][0]["path"] == "components[0].n"
    spec = client.get("/api/presets/ray_bending_bump").json()
    spec["components"].append(dict(spec["components"][0], name="twin"))
    r = client.post("/api/preview", json={"spec": spec})
    assert r.status_code == 422
    assert {e["path"] for e in r.json()["errors"]} == {"components[0]", "components[1]"}
    r = client.post("/api/preview", json={"spec": {"components": "nope"}})
    assert r.status_code == 422


def test_save_refuses_to_overwrite_without_permission(client, tmp_path):
    spec = client.get("/api/presets/ray_bending_bump").json()
    assert client.put("/api/specs/my run", json=spec).status_code == 200
    assert (tmp_path / "simulations" / "my_run.json").exists()
    assert client.put("/api/specs/my run", json=spec).status_code == 409
    assert client.put("/api/specs/my run?overwrite=true", json=spec).status_code == 200
    listed = client.get("/api/specs").json()
    assert listed == [{"name": "my_run", "title": spec["name"]}]
    assert client.get("/api/specs/my_run").json()["name"] == spec["name"]


def test_run_returns_paths_and_saves(client, tmp_path):
    spec = client.get("/api/presets/ray_bending_bump").json()
    body = client.post("/api/run", json={"spec": spec}).json()
    line = body["lines"][0]
    assert body["n_rays"] == 16 and len(line["paths"]) == 16  # 15 cells -> 16 rays
    first = line["paths"][0]["points"]
    assert len(first) > 10 and first[0][2] < first[-1][2]
    assert (tmp_path / body["folder"] / "summary.json").exists()


def test_find_root_walks_up_to_the_project(tmp_path):
    from grinray.server.app import find_root

    (tmp_path / "pyproject.toml").write_text("")
    deep = tmp_path / "a" / "b"
    deep.mkdir(parents=True)
    assert find_root(deep) == tmp_path.resolve()


@pytest.mark.parametrize(
    "expr",
    [
        "sqrt(-1)",  # complex constant
        "1 + 1e-3/x",  # n <= 0 near x = 0-, away from the 5x5x5 probe grid
        "1.5 - 2*exp(-(x - 0.0013)**2/1e-9)",  # thin dip below zero between probe points
        "sqrt(x) + 1",  # NaN for x < 0
    ],
)
def test_invalid_values_anywhere_give_422_on_the_component(client, expr):
    spec = client.get("/api/presets/ray_bending_bump").json()
    spec["components"][0]["n"] = expr
    r = client.post("/api/preview", json={"spec": spec})
    assert r.status_code == 422, r.text
    assert r.json()["errors"][0]["path"].startswith("components[0]")


def test_preview_returns_the_built_boxes(client, tmp_path):
    np.save(tmp_path / "rho.npy", np.full((21, 21, 21), 1.2))
    spec = client.get("/api/presets/ray_bending_bump").json()
    air = {**CATALOGUE["air"].fill(), "rho": "", "rho_file": "rho.npy"}
    spec["components"][0].update(mode="species", spacing=5e-4, species=[air])
    body = client.post("/api/preview", json={"spec": spec}).json()
    assert np.allclose(body["boxes"][0]["size"], [0.01, 0.01, 0.01])
    assert np.allclose(body["boxes"][0]["center"], spec["components"][0]["center"])


def test_run_payload_has_segments_for_both_traces(client):
    spec = client.get("/api/presets/ray_bending_bump").json()
    spec["components"][0]["under_test"] = True
    spec["stops"] = [{"name": "s", "center": [0, 0, 0.05], "transmission": "1"}]
    body = client.post("/api/run", json={"spec": spec}).json()
    m, p, line = body["n_rays"], len(body["planes_z"]), body["lines"][0]
    assert decode(line["object"]["states"]).shape == (m, p, 6)
    assert decode(line["reference"]["uv"]).shape == (m, 2)
    assert line["sensor"]["pixels"] == spec["detector"]["pixels"]
    assert all("ray" in q for q in line["paths"])


def test_run_returns_one_entry_per_line(client):
    spec = load_preset("ray_bending_bump").to_dict()
    spec["wavelengths"] = [{"lam": 4.861e-7, "weight": 1}, {"lam": 6.563e-7, "weight": 1}]
    r = client.post("/api/run", json={"spec": spec})
    assert r.status_code == 200
    body = r.json()
    assert [ln["lam"] for ln in body["lines"]] == [4.861e-7, 6.563e-7]
    assert body["lines"][0]["paths"] and body["lines"][1]["sensor"]["pixels"]


def test_materials_and_disperses_like(client):
    mats = client.get("/api/materials").json()
    bk7 = next(m for m in mats if m["key"] == "nbk7")
    assert bk7["fill"]["K_valid"] and "SCHOTT" in bk7["source"]
    d = client.post("/api/disperses-like",
                    json={"key": "nbk7", "lam_ref": 5.5e-7, "T_ref": 293.15}).json()  # fmt: skip
    assert "lam" in d["term"] and d["n_valid"]
    assert client.post("/api/disperses-like", json={"key": "nope", "lam_ref": 5.5e-7,
                                                    "T_ref": 293.15}).status_code == 404  # fmt: skip


def test_preview_at_a_line(client):
    spec = load_preset("chromatic_lens").to_dict()
    blue = client.post("/api/preview", json={"spec": spec, "line": 0}).json()
    red = client.post("/api/preview", json={"spec": spec, "line": 2}).json()
    assert decode(blue["side"]).max() > decode(red["side"]).max()  # n(F) > n(C)


def test_a_spec_error_keeps_its_path(client):
    spec = load_preset("ray_bending_bump").to_dict()
    spec["options"]["wavelength"] = 5.5e-7
    r = client.post("/api/preview", json={"spec": spec})
    assert r.status_code == 422 and r.json()["errors"][0]["path"] == "options.wavelength"


def test_a_version_2_file_is_listed_unreadable_and_refused(tmp_path):
    from fastapi.testclient import TestClient

    from grinray.server.app import create_app

    (tmp_path / "simulations").mkdir()
    old = load_preset("grin_lens_focus").to_dict()
    old["version"] = 2
    (tmp_path / "simulations" / "old.json").write_text(json.dumps(old))
    c = TestClient(create_app(tmp_path))
    assert "(unreadable)" in c.get("/api/specs").json()[0]["title"]
    r = c.get("/api/specs/old")
    assert r.status_code == 422 and "version 2" in r.json()["errors"][0]["message"]


def test_eos_route_lists_the_menu(client):
    r = client.get("/api/eos")
    keys = {e["key"] for e in r.json()}
    assert {"ideal_air", "kell_water", "linear_nbk7", "linear_f2", "constant"} <= keys
    air = next(e for e in r.json() if e["key"] == "ideal_air")
    assert air["fill"]["rho"].startswith("p*") and air["group"] == "gas"


def test_preview_and_slice_shade_T_and_p(client):
    spec = client.get("/api/presets/plume_bos_background").json()
    r = client.post("/api/slice", json={"spec": spec, "plane": "xz", "cut": 0.0,
                                        "window": [-1e-4, 1e-4, -1e-4, 1e-4], "nx": 1, "ny": 1,
                                        "quantity": "T"})  # fmt: skip
    assert r.status_code == 200 and r.json()["quantity"] == "T"
    assert r.json()["reference"] == pytest.approx(300.0)
    assert decode(r.json()["slice"])[0, 0] == pytest.approx(300.0, abs=0.1)  # 600 - 300
    p = client.post("/api/preview", json={"spec": spec, "quantity": "p"}).json()
    assert p["quantity"] == "p" and p["reference"] == pytest.approx(101325.0)
    assert any("somewhere in the box" in w["message"] for w in p["field_warnings"])
    bad = client.post("/api/preview", json={"spec": spec, "quantity": "rho"})
    assert bad.status_code == 422


@pytest.mark.parametrize("preset", ["grin_lens_focus", "phase_object_bos"])
def test_T_shading_works_without_state_expressions(client, preset):
    spec = client.get(f"/api/presets/{preset}").json()
    r = client.post("/api/preview", json={"spec": spec, "quantity": "T"})
    assert r.status_code == 200


def test_run_with_an_at_rest_state_and_its_errors(client):
    spec = client.get("/api/presets/ray_bending_bump").json()
    spec["components"][0]["under_test"] = True
    spec["components"][0]["reference"] = {"n": "1.0"}
    body = client.post("/api/run", json={"spec": spec}).json()
    assert decode(body["lines"][0]["reference"]["uv"]).shape[0] == body["n_rays"]
    spec["components"][0]["reference"] = {"n": "1.0 + foo"}
    r = client.post("/api/run", json={"spec": spec})
    assert r.status_code == 422
    assert "components[0].reference.n" in [e["path"] for e in r.json()["errors"]]
