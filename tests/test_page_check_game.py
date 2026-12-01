"""0.61 in Chromium (as test_page.py): Check this game on a game's page, the model page's keys, and the
accessibility of what the status bar and toasts say."""

import os

import pytest

from test_page import app, browser, page  # noqa: F401 - fixtures
from test_pipeline import weapon_dir  # noqa: F401 - fixture

pytest.importorskip("playwright.sync_api")


def shot(page, name):
    if os.environ.get("DARKSTL_SCREENSHOTS"):
        page.screenshot(path=os.path.join(os.environ["DARKSTL_SCREENSHOTS"], f"{name}.png"))


def add_game(page, folder):
    page.wait_for_selector("#first-add-folder")
    page.click("#first-add-folder")
    page.fill("#folder-path", str(folder))
    page.wait_for_selector("text=Recognised as Dark Souls III.")
    page.click("#add-folder-dialog-ok")
    page.wait_for_selector("#kind-tiles")


def test_check_this_game_shows_a_table_and_saves_a_report(page, app, weapon_dir, tmp_path):  # noqa: F811
    out = tmp_path / "exports"
    page.wait_for_selector("#first-add-folder")
    page.evaluate(f"() => window.__darkstl.platform.api('settings_set', {{ export_dir: {str(out)!r} }})")
    add_game(page, weapon_dir)
    page.click("#game-check-sample")
    page.wait_for_selector("#game-check-table tbody tr", timeout=60000)
    assert "Weapons" in page.inner_text("#game-check-table")
    assert "All opened" in page.inner_text("#game-check-result")
    page.locator("#game-check").scroll_into_view_if_needed()
    shot(page, "game-check")
    page.click("#game-check-report")
    page.wait_for_selector("text=Saved a report of the check")
    assert list(out.glob("*game check*.zip"))


def test_the_model_pages_keys(page, app, weapon_dir):  # noqa: F811
    add_game(page, weapon_dir)
    page.click('#kind-tiles [data-sub="Weapons"]')
    page.wait_for_selector(".results [data-model]")
    ids = page.eval_on_selector_all(".results [data-model]", "els => els.map((e) => e.dataset.model)")
    assert len(ids) >= 2
    page.locator(".results [data-model]").first.dblclick()
    page.wait_for_selector(f'#model-page[data-model="{ids[0]}"]')
    page.keyboard.press("PageDown")
    page.wait_for_selector(f'#model-page[data-model="{ids[1]}"]')
    page.keyboard.press("PageUp")
    page.wait_for_selector(f'#model-page[data-model="{ids[0]}"]')
    page.keyboard.press("2")
    page.wait_for_selector('#inspector[data-tab="textures"]')
    page.keyboard.press("?")
    page.wait_for_selector("#keys-dialog")
    assert "PageDown" in page.inner_text("#keys-dialog")
    shot(page, "model-keys")
    page.keyboard.press("Escape")
    page.wait_for_selector("#keys-dialog", state="detached")


def test_home_says_when_a_newer_version_is_out(page, app, weapon_dir):  # noqa: F811
    import json
    import time

    kept = app.service.config.path.parent / "update.json"
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_text(json.dumps({"tag": "v99.0.0", "url": "https://github.com/DrFlGd/Dark-STL/releases/tag/v99.0.0",
                                "checked": time.time()}), "utf-8")
    add_game(page, weapon_dir)
    page.goto(page.url.split("#")[0] + "#/")
    page.wait_for_selector("#update-note", timeout=10000)
    assert "99.0.0" in page.inner_text("#update-note")
    page.click("#update-later")
    page.wait_for_selector("#update-note", state="detached")
    page.goto(page.url.split("#")[0] + "#/about")
    page.wait_for_selector("#about-update-link")


def test_at_1280_the_details_pane_opens_over_the_results(browser, app, weapon_dir):  # noqa: F811
    page = browser.new_page(viewport={"width": 1280, "height": 720})
    page.goto(app.url)
    add_game(page, weapon_dir)
    page.click('#kind-tiles [data-sub="Weapons"]')
    page.wait_for_selector(".results [data-model]")
    results = page.eval_on_selector(".browse-main", "e => e.getBoundingClientRect().width")
    page.locator(".results [data-model]").first.click()
    page.click("#rail-details")
    page.wait_for_selector("#inspector.open.over #model-summary")
    shot(page, "details-over-1280")
    assert page.eval_on_selector(".browse-main", "e => e.getBoundingClientRect().width") == results  # not squeezed
    page.click("#inspector-fold")
    page.wait_for_selector("#inspector:not(.open)")
    # at 1400 there's room: beside the results
    page.set_viewport_size({"width": 1500, "height": 900})
    page.reload()
    page.wait_for_selector(".results [data-model]")
    page.locator(".results [data-model]").first.click()
    page.wait_for_selector("#inspector.open:not(.over) #model-summary")
    assert page.evaluate("window.__errors") == []
    page.close()
