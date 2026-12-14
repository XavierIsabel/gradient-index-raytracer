"""Browser smoke test of the scene editor (run with: uv run pytest -m e2e)."""

import shutil
import socket
import threading
import time

import pytest
import uvicorn

from grinray.server.app import STATIC, create_app

pytestmark = pytest.mark.e2e
CHROMIUM = shutil.which("chromium") or shutil.which("chromium-browser")


@pytest.fixture
def server(tmp_path):
    if not (STATIC / "index.html").exists() or not CHROMIUM:
        pytest.skip("needs web build (npm run build) and chromium")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(create_app(tmp_path), port=port, log_level="warning"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    while not srv.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True
    t.join(5)


def test_drag_hover_and_run(server):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROMIUM)
        page = browser.new_page(viewport={"width": 1400, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(server + "/?preset=ray_bending_bump")
        side = page.get_by_test_id("side-view")
        page.wait_for_function(
            "document.querySelector('[data-testid=side-view]')?.dataset.preview >= '1'"
        )
        # accurate shading: one sample per device pixel over the plotted window
        for tid in ("side-shading", "cs-shading"):
            page.wait_for_function(
                f"document.querySelector('[data-testid={tid}]').dataset.exact === '1'"
            )
            w, cw = page.get_by_test_id(tid).evaluate("c => [c.width, c.clientWidth]")
            assert w == cw  # device scale factor 1
        box = page.get_by_test_id("box-0").bounding_box()
        z_before = page.get_by_test_id("field-center-z").input_value()
        cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        page.mouse.move(cx, cy)
        page.mouse.down()
        page.mouse.move(cx + 60, cy, steps=5)
        page.mouse.up()
        page.wait_for_function(
            "document.querySelector('[data-testid=side-view]').dataset.preview >= '2'"
        )
        assert page.get_by_test_id("field-center-z").input_value() != z_before

        cross = page.get_by_test_id("cross-section")
        z1 = cross.get_attribute("data-z")
        sb = side.bounding_box()
        page.mouse.move(sb["x"] + 50, sb["y"] + sb["height"] / 2)
        assert cross.get_attribute("data-z") != z1

        page.get_by_test_id("run").click()
        page.wait_for_selector("[data-testid=ray]", timeout=60_000)
        assert page.locator("[data-testid=ray]").count() == 16
        assert not errors, errors
        browser.close()


def _open(p, server, preset="ray_bending_bump"):
    browser = p.chromium.launch(executable_path=CHROMIUM)
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"{server}/?preset={preset}")
    page.wait_for_function(
        "document.querySelector('[data-testid=side-view]')?.dataset.preview >= '1'"
    )
    return browser, page, errors


def test_rays_in_cross_section_hover_readout_and_options(server):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser, page, errors = _open(p, server)
        sb = page.get_by_test_id("side-view").bounding_box()
        page.mouse.move(sb["x"] + sb["width"] * 0.5, sb["y"] + sb["height"] / 2)
        readout = page.get_by_test_id("side-readout").text_content()
        assert "n = 1.0" in readout and "z =" in readout
        page.get_by_test_id("run").click()
        page.wait_for_selector("[data-testid=ray]", timeout=60_000)
        page.mouse.move(sb["x"] + sb["width"] * 0.5, sb["y"] + sb["height"] / 2)
        assert page.locator("[data-testid=ray-dot]").count() == 16
        page.get_by_test_id("show-rays").uncheck()
        assert page.locator("[data-testid=ray-dot]").count() == 0
        assert page.locator("[data-testid=ray]").count() == 0
        page.get_by_test_id("options").click()
        assert page.locator("[data-testid=line-row]").count() == 1
        assert not errors, errors
        browser.close()


def test_rays_stay_outdated_after_an_edit_during_the_run(server):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser, page, errors = _open(p, server)
        held = []
        page.route("**/api/run", lambda route: held.append(route))
        page.get_by_test_id("run").click()
        page.wait_for_function("1", timeout=1000)
        box = page.get_by_test_id("box-0").bounding_box()
        cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        page.mouse.move(cx, cy)
        page.mouse.down()
        page.mouse.move(cx + 40, cy, steps=4)
        page.mouse.up()
        page.wait_for_function(
            "document.querySelector('[data-testid=side-view]').dataset.preview >= '2'"
        )
        assert held, "run request was not intercepted"
        held[0].continue_()
        page.wait_for_selector("[data-testid=ray]", timeout=60_000)
        assert "outdated" in page.locator(".badge").text_content()
        assert not errors, errors
        browser.close()


def test_overlap_marks_the_component_list(server):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser, page, errors = _open(p, server)
        page.get_by_text("+ component").click()  # a new box in the middle: overlaps the bump
        page.wait_for_selector(".list .err")
        assert page.locator(".list .err").count() == 2
        assert not errors, errors
        browser.close()


def test_rows_in_y_need_a_height_and_show_in_the_cross_section(server):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser, page, errors = _open(p, server)
        page.locator(".list button", has_text="source").click()
        rows = page.get_by_label("rays in y")
        rows.fill("5")
        rows.press("Enter")
        page.wait_for_selector("text=height is 0")
        assert page.locator(".list .err", has_text="source").count() == 1
        h = page.get_by_test_id("source-height")
        h.fill("16")
        h.press("Enter")
        page.wait_for_function("!document.body.innerText.includes('height is 0')")
        assert page.get_by_test_id("overlap-note").count() == 1
        page.get_by_test_id("run").click()
        page.wait_for_selector("[data-testid=ray]", timeout=60_000)
        sb = page.get_by_test_id("side-view").bounding_box()
        page.mouse.move(sb["x"] + sb["width"] * 0.3, sb["y"] + sb["height"] / 2)
        assert page.locator("[data-testid=ray-dot]").count() == 96  # 15 x 5 cells -> 16 x 6 rays
        assert not errors, errors
        browser.close()


def test_source_panel_shows_only_the_fields_of_its_kind(server):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser, page, errors = _open(p, server)  # collimated beam
        page.locator(".list button", has_text="source").click()
        assert page.get_by_label("rays in x").count() == 1
        assert page.get_by_label("cone half-angle").count() == 0
        assert page.get_by_label("dark fraction").count() == 0
        page.locator(".ed select").first.select_option("background")
        assert page.get_by_label("cone half-angle").count() == 1
        assert not errors, errors
        browser.close()


def _run_and_wait(page):
    page.get_by_test_id("run").click()
    page.wait_for_selector("[data-testid=ray]", timeout=120_000)


def test_sensor_view_compares_with_the_reference(server):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser, page, errors = _open(p, server)  # the bump is the object under test
        _run_and_wait(page)
        page.get_by_test_id("view-sensor").click()
        page.get_by_test_id("tab-difference").first.click()
        diff = page.get_by_test_id("sensor-image").first
        assert float(diff.get_attribute("data-abssum")) > 0  # the bump redistributes light
        assert (
            abs(float(diff.get_attribute("data-sum")))
            < 1e-6 * float(diff.get_attribute("data-abssum")) + 1e-12
        )  # power conserved
        page.get_by_test_id("tab-motion").first.click()
        assert page.locator("[data-testid=arrow]").count() > 0
        assert not errors, errors
        browser.close()


def test_stops_apply_live_without_a_new_run(server):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser, page, errors = _open(p, server)
        page.get_by_test_id("add-stop").click()
        _run_and_wait(page)
        runs = []
        page.on("request", lambda r: runs.append(r.url) if "/api/run" in r.url else None)
        img = page.get_by_test_id("sensor-image").first
        assert float(img.get_attribute("data-sum")) > 0
        z_mm = float(page.get_by_test_id("stop-center-z").input_value())
        assert (
            abs(float(page.get_by_test_id("cross-section").get_attribute("data-z")) - z_mm * 1e-3)
            < 1e-9
        )
        page.locator(".ed textarea").fill("0")
        page.wait_for_function(
            "document.querySelector('[data-testid=sensor-image]').dataset.sum === '0'", timeout=5000
        )
        assert runs == [] and "outdated" not in page.locator(".badge").text_content()
        assert not errors, errors
        browser.close()


def test_a_stop_inside_a_component_is_reported_on_the_stop(server):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser, page, errors = _open(p, server, "grin_lens_focus")
        page.get_by_test_id("add-stop").click()
        z = page.get_by_test_id("stop-center-z")
        z.fill("10")  # inside the rod (0 … 20 mm)
        z.press("Enter")
        page.wait_for_selector("text=inside component")
        assert page.locator(".list .err", has_text="stop").count() == 1
        assert not errors, errors
        browser.close()


def test_the_run_badge_follows_live_stop_checks(server):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser, page, errors = _open(p, server)
        _run_and_wait(page)
        before = page.locator(".badge").text_content()
        page.get_by_test_id("add-stop").click()
        page.locator(".ed textarea").fill("step(0.000001**2 - x**2)")  # a 2 µm slit
        page.wait_for_function(
            f"document.querySelector('.badge').textContent !== {before!r}", timeout=5000
        )
        assert "flag" in page.locator(".badge").text_content()
        assert "outdated" not in page.locator(".badge").text_content()
        assert not errors, errors
        browser.close()


def test_shape_and_surface_can_be_edited(server):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser, page, errors = _open(p, server)  # the bump box is selected
        before = int(page.get_by_test_id("side-view").get_attribute("data-preview"))
        page.locator(".shapes summary").click()
        wait = "+document.querySelector('[data-testid=side-view]').dataset.preview >= {}"
        page.locator(".shape", has_text="sphere").get_by_role("button").click()
        page.wait_for_function(wait.format(before + 1))
        page.get_by_test_id("surface").select_option("sharp")
        page.wait_for_function(wait.format(before + 2))
        assert page.get_by_test_id("shape").input_value() == "region"
        assert page.locator(".list .err").count() == 0
        _run_and_wait(page)
        assert not errors, errors
        browser.close()


def test_lines_run_in_colour_and_ranges_show(server):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser, page, errors = _open(p, server)
        page.get_by_test_id("options").click()
        page.get_by_test_id("common-lines").select_option(label="F/d/C (486.1 / 587.6 / 656.3 nm)")
        assert page.locator("[data-testid=line-row]").count() == 3
        page.get_by_test_id("run").click()
        page.wait_for_selector("[data-testid=ray]", timeout=90_000)
        rays = page.locator("[data-testid=ray]")
        lines = {rays.nth(i).get_attribute("data-line") for i in range(rays.count())}
        assert lines == {"0", "1", "2"}
        page.get_by_test_id("box-0").click()
        assert page.locator("[data-testid=range-chip]").count() >= 2
        assert not errors, errors
        browser.close()


def test_sensor_shows_tube_image_and_hit_dots(server):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser, page, errors = _open(p, server, preset="grin_lens_focus")
        page.get_by_test_id("run").click()
        page.wait_for_selector("[data-testid=ray]", timeout=90_000)
        assert float(page.get_by_test_id("sensor-image").first.get_attribute("data-sum")) > 0
        page.get_by_test_id("hits-toggle").first.check()
        assert page.locator("[data-testid=hit-dot]").count() > 100
        assert not errors, errors
        browser.close()


def test_scene_and_sensor_share_the_screen_with_a_divider(server):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser, page, errors = _open(p, server, preset="grin_lens_focus")
        page.evaluate("localStorage.clear()")
        page.get_by_test_id("run").click()
        page.wait_for_selector("[data-testid=ray]", timeout=90_000)
        assert page.locator("[data-testid=sensor-image]").count() == 1  # no small copy
        page.get_by_test_id("view-scene").click()
        assert not page.get_by_test_id("sensor-pane").is_visible()
        page.get_by_test_id("view-sensor").click()
        assert not page.get_by_test_id("side-view").is_visible()
        row = page.get_by_test_id("split-row").bounding_box()
        d = page.get_by_test_id("split-divider").bounding_box()
        page.mouse.move(d["x"] + d["width"] / 2, d["y"] + d["height"] / 2)
        page.mouse.down()
        page.mouse.move(row["x"] + row["width"] * 0.5, row["y"] + row["height"] / 2, steps=5)
        page.mouse.up()
        assert page.get_by_test_id("side-view").is_visible()
        assert page.get_by_test_id("sensor-pane").is_visible()
        w = page.get_by_test_id("sensor-pane").bounding_box()["width"]
        assert abs(w - row["width"] * 0.5) < 0.1 * row["width"]
        assert not errors, errors
        browser.close()


def test_equation_of_state_menu_T_profile_and_shading(server):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser, page, errors = _open(p, server, preset="chromatic_lens")
        page.get_by_test_id("box-0").click()
        page.get_by_test_id("eos-menu").first.select_option("constant")
        page.wait_for_selector("[data-testid=field-warning]:has-text('paired with')")
        page.get_by_test_id("material-menu").first.select_option("nbk7")  # paired again
        page.get_by_test_id("T-profile").select_option(label="Gaussian hot spot")
        page.wait_for_selector("[data-testid=field-warning]:has-text('geometry is not expanded')")
        before = page.get_by_test_id("side-view").get_attribute("data-preview")
        page.get_by_test_id("shade-T").click()
        page.wait_for_function(
            "b => document.querySelector('[data-testid=side-view]').dataset.preview !== b",
            arg=before,
        )
        assert "T − T_amb" in page.get_by_test_id("colorbar-label").text_content()
        sb = page.get_by_test_id("side-view").bounding_box()
        page.mouse.move(sb["x"] + sb["width"] / 2, sb["y"] + sb["height"] / 2)
        assert " K" in page.get_by_test_id("side-readout").text_content()
        assert not errors, errors
        browser.close()


def test_sensor_grey_scale_log_and_shared(server):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser, page, errors = _open(p, server)  # the bump is the object under test
        page.evaluate("localStorage.clear()")
        _run_and_wait(page)
        page.get_by_test_id("view-sensor").click()
        page.get_by_test_id("tab-reference").first.click()
        img = page.get_by_test_id("sensor-image").first
        legend = page.get_by_test_id("sensor-legend")
        own = legend.text_content()
        assert "linear, white = " in own and "W/pixel" in own and "of white" not in own
        page.get_by_test_id("scale-shared").first.check()
        shared = legend.text_content()
        assert "with object max = " in shared and "of white" in shared
        assert float(img.get_attribute("data-sum")) > 0
        page.get_by_test_id("scale-log").first.check()
        assert "log, 4 decades" in legend.text_content()
        assert float(img.get_attribute("data-sum")) > 0
        page.reload()  # the settings are remembered
        page.wait_for_function(
            "document.querySelector('[data-testid=side-view]')?.dataset.preview >= '1'"
        )
        assert page.get_by_test_id("scale-log").first.is_checked()
        assert page.get_by_test_id("scale-shared").first.is_checked()
        assert not errors, errors
        browser.close()


def test_at_rest_state_is_the_reference(server):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser, page, errors = _open(p, server)  # the bump is under test
        page.get_by_role("button", name="◎ bump").click()
        page.get_by_test_id("reference-add").click()  # at rest = same as loaded
        assert "same as loaded" in page.get_by_test_id("reference-summary").inner_text()
        _run_and_wait(page)
        page.get_by_test_id("view-sensor").click()
        page.get_by_test_id("tab-difference").first.click()
        diff = page.get_by_test_id("sensor-image").first
        assert float(diff.get_attribute("data-abssum")) == 0  # identical traces
        page.get_by_test_id("view-scene").click()
        page.get_by_test_id("state-at-rest").click()
        field = page.get_by_label("n(x, y, z, lam, T, p)", exact=False)
        field.fill("1.0")
        page.wait_for_timeout(600)  # ExprField commits 300 ms after typing
        assert "at rest: n" in page.get_by_test_id("reference-summary").inner_text()
        with page.expect_response("**/api/run", timeout=120_000):  # rays of run 1 are shown
            page.get_by_test_id("run").click()
        page.wait_for_function(
            "!document.querySelector('.badge')?.textContent.includes('outdated')"
        )
        page.get_by_test_id("view-sensor").click()
        page.get_by_test_id("tab-difference").first.click()
        diff = page.get_by_test_id("sensor-image").first
        assert float(diff.get_attribute("data-abssum")) > 0
        page.get_by_test_id("view-scene").click()
        page.get_by_test_id("state-loaded").click()
        page.get_by_test_id("under-test").uncheck()
        page.get_by_test_id("under-test").check()
        assert page.get_by_test_id("reference-add").count() == 1  # unticking cleared it
        assert not errors, errors
        browser.close()


def test_a_common_profile_used_at_rest_changes_only_the_at_rest_state(server):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser, page, errors = _open(p, server)
        page.get_by_role("button", name="◎ bump").click()
        page.get_by_test_id("reference-add").click()
        page.get_by_test_id("state-at-rest").click()
        page.get_by_text("Common profiles").click()
        page.locator(".p", has_text="Uniform glass block").get_by_role("button", name="use").click()
        assert "at rest: n" in page.get_by_test_id("reference-summary").inner_text()
        page.get_by_test_id("state-loaded").click()
        n_field = page.get_by_label("n(x, y, z, lam, T, p)", exact=False)
        assert "exp(" in n_field.input_value()  # the loaded bump is unchanged
        assert not errors, errors
        browser.close()


def test_the_ambient_can_be_made_of_air(server):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser, page, errors = _open(p, server, preset="phase_object_bos")  # ambient: vacuum
        page.get_by_role("button", name="ambient", exact=True).click()
        page.get_by_label("matter (ρ, K)").check()
        page.get_by_test_id("ambient-add-species").click()
        page.get_by_test_id("material-menu").first.select_option("air")
        page.get_by_test_id("eos-menu").first.select_option("ideal_air")
        page.wait_for_function(
            "() => /n_amb = 1\\.0002/.test(document.body.innerText)", timeout=10_000
        )
        assert not errors, errors
        browser.close()
