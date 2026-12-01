"""The page when something goes wrong (in Chromium, as test_page.py): a model that won't open has a page that says
what can be done, its card is marked, errors are kept in Activity, a folder with no models keeps the dialog open,
the wrong game chosen is said, and About has the diagnostics."""

import os

import pytest

from test_page import app, browser, page  # noqa: F401 - fixtures
from test_pipeline import weapon_dir  # noqa: F401 - fixture

pytest.importorskip("playwright.sync_api")


def shot(page, name):
    """A screenshot for a look (DARKSTL_SCREENSHOTS=<folder>), as test_page.py takes them."""
    if os.environ.get("DARKSTL_SCREENSHOTS"):
        page.screenshot(path=os.path.join(os.environ["DARKSTL_SCREENSHOTS"], f"{name}.png"))


def test_a_model_that_wont_open_says_what_can_be_done(page, app, weapon_dir):  # noqa: F811
    broken = weapon_dir / "parts" / "wp_a_0950.partsbnd.dcx"
    broken.write_bytes(b"DCX\0" + b"\x01" * 200)
    page.click("#first-add-folder")
    page.fill("#folder-path", str(weapon_dir))
    page.wait_for_selector("text=Recognised as Dark Souls III.")
    page.click("#add-folder-dialog-ok")
    page.wait_for_selector('#kind-tiles [data-sub="Weapons"]')
    ids = page.evaluate("async () => (await window.__darkstl.platform.api('models_query', { game: 'Dark Souls III' })).items.map((m) => [m.id, m.stem])")
    bad = next(i for i, stem in ids if "0950" in stem)
    page.goto(f"{page.url.split('#')[0]}#/model/{bad}")
    page.wait_for_selector("#model-error", timeout=30000)
    text = page.inner_text("#model-error")
    assert "FormatError" not in text and "Error:" not in text
    for button in ("#model-error-retry", "#model-error-files", "#model-error-copy", "#model-error-back"):
        assert page.locator(button).count() == 1
    page.wait_for_function("document.querySelector('#mp-name').textContent.toLowerCase().includes('0950')")
    shot(page, "model-error")
    page.click("#model-error-files")
    page.wait_for_selector("#model-files-dialog, [id^=model-files]", timeout=10000)
    page.keyboard.press("Escape")
    # its card is marked now, and the filter finds it
    page.click("#model-error-back")
    page.goto(f"{page.url.split('#')[0]}#/search")
    page.wait_for_selector("#filter-broken")
    page.click("#filter-broken")
    page.wait_for_selector(f'.results [data-model="{bad}"] .card-broken-badge, .results [data-model="{bad}"]', timeout=10000)


def test_errors_are_kept_in_activity(page, app):
    page.wait_for_selector("#status-activity")
    page.evaluate("() => import('./ui/api.js').then((m) => m.showError(Object.assign(new Error('Something broke.'), { ref: 'AB12', kind: 'internal' }), { about: 'testing' }))")
    page.wait_for_selector("#toast.toast-error")
    assert page.inner_text("#status-activity").lower().startswith("1 problem")
    page.click("#status-activity")
    page.wait_for_selector("#activity-panel")
    shot(page, "activity")
    shown = page.inner_text("#activity-panel").lower()  # (the drafting skin writes the status bar in capitals)
    assert "something broke." in shown and "ref ab12" in shown
    page.click("#status-activity")
    assert page.inner_text("#status-activity").lower() == "activity"  # seen


def test_a_folder_with_no_models_keeps_the_dialog_open(page, app, tmp_path):
    junk = tmp_path / "Random stuff"
    junk.mkdir()
    (junk / "readme.txt").write_text("hi")
    page.click("#first-add-folder")
    page.fill("#folder-path", str(junk))
    page.select_option("#folder-game", "Elden Ring")
    page.wait_for_selector("#folder-mismatch")
    shot(page, "folder-mismatch")
    assert "eldenring.exe" in page.inner_text("#folder-mismatch")
    page.click("#add-folder-dialog-ok")
    page.wait_for_selector("#folder-empty-dialog", timeout=20000)
    shot(page, "folder-empty")
    assert "Elden Ring" in page.inner_text("#folder-empty-what")
    assert "No Elden Ring models were found" in page.inner_text("#folder-empty-notes")
    page.wait_for_selector("#folder-checks li")
    assert page.locator('#folder-checks li[data-ok="false"]').count() >= 2  # not recognised, no models
    page.click("#folder-empty-dialog-ok")  # choose another folder: this one is taken off
    page.wait_for_selector("#add-folder-dialog")
    games = page.evaluate("async () => (await window.__darkstl.platform.api('overview')).games.length")
    assert games == 0


def test_about_has_the_diagnostics(page, app):
    page.goto(f"{page.url.split('#')[0]}#/about")
    page.wait_for_selector("#about-diagnostics")
    page.click("#about-diagnostics summary >> nth=0")
    page.wait_for_selector("#diag-text")
    assert "Dark STL" in page.inner_text("#diag-text")
    shot(page, "about-diagnostics")
    assert page.locator("#diag-report").count() == 1
